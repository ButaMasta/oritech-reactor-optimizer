// src/rl/reactor_gym.inl
namespace reactor_optimizer::rl {

template <size_t W, size_t H, core::ReactorConfig Config>
VectorEnvManager<W, H, Config>::VectorEnvManager(int count, torch::Device dev) 
    : num_envs(count), device(dev), current_step(0) { reset_all(); }

template <size_t W, size_t H, core::ReactorConfig Config>
torch::Tensor VectorEnvManager<W, H, Config>::get_observations() {
    using namespace torch::indexing;
    auto obs = torch::zeros({num_envs, 8, H, W}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    
    // Vectorized one-hot encoding for the 8 block channels
    for (int c = 0; c < 8; ++c) {
        obs.index_put_({Slice(), c, Slice(), Slice()}, (grids == c).to(torch::kFloat32));
    }
    return obs;
}

template <size_t W, size_t H, core::ReactorConfig Config>
torch::Tensor VectorEnvManager<W, H, Config>::reset_all() {
    current_step = 0;
    grids = torch::full({num_envs, H, W}, static_cast<uint8_t>(core::BlockType::QuadRod), 
                        torch::TensorOptions().dtype(torch::kUInt8).device(device));
    return get_observations();
}

template <size_t W, size_t H, core::ReactorConfig Config>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> 
VectorEnvManager<W, H, Config>::step_all(torch::Tensor actions) {
    using namespace torch::indexing;

    // 1. DECODE THE ACTION
    int64_t spatial_size = W * H;
    torch::Tensor block_type = (actions / spatial_size).to(torch::kLong);
    torch::Tensor flat_pos = (actions % spatial_size).to(torch::kLong);
    torch::Tensor y = (flat_pos / static_cast<int64_t>(W)).to(torch::kLong);
    torch::Tensor x = (flat_pos % static_cast<int64_t>(W)).to(torch::kLong);

    torch::Tensor batch_idx = torch::arange(num_envs, torch::TensorOptions().dtype(torch::kLong).device(device));
    grids.index_put_({batch_idx, y, x}, block_type.to(torch::kUInt8));
    
    current_step++;
    bool is_done = (current_step >= MAX_EPISODE_STEPS);

    // =========================================================================
    // DENSE PROXY REWARDS (Calculated every step using insanely fast tensor math)
    // =========================================================================
    
    // Create boolean masks [Num_Envs, 1, H, W]
    auto is_empty  = (grids == static_cast<uint8_t>(core::BlockType::Empty)).to(torch::kFloat32).unsqueeze(1);
    auto is_single = (grids == static_cast<uint8_t>(core::BlockType::SingleRod)).to(torch::kFloat32).unsqueeze(1);
    auto is_double = (grids == static_cast<uint8_t>(core::BlockType::DoubleRod)).to(torch::kFloat32).unsqueeze(1);
    auto is_quad   = (grids == static_cast<uint8_t>(core::BlockType::QuadRod)).to(torch::kFloat32).unsqueeze(1);
    auto is_ref    = (grids == static_cast<uint8_t>(core::BlockType::Reflector)).to(torch::kFloat32).unsqueeze(1);
    auto is_rod    = is_single + is_double + is_quad;

    // Base Oritech Pulse Logic
    auto base_pulses = is_single * 1.0f + is_double * 4.0f + is_quad * 12.0f;
    auto outbound    = is_single * 1.0f + is_double * 2.0f + is_quad * 4.0f;

    // Build a 3x3 Cross Kernel to instantly sum adjacent neighbors
    auto cross_kernel = torch::tensor({{{{0.0f, 1.0f, 0.0f},
                                         {1.0f, 0.0f, 1.0f},
                                         {0.0f, 1.0f, 0.0f}}}}, 
                                      torch::TensorOptions().dtype(torch::kFloat32).device(device));

    // Convolve to find incoming neighbor pulses and reflector bounces
    auto incoming_bonus = torch::conv2d(outbound, cross_kernel, /*bias=*/{}, /*stride=*/1, /*padding=*/1);
    auto ref_bounces    = torch::conv2d(is_ref, cross_kernel, /*bias=*/{}, /*stride=*/1, /*padding=*/1);

    // Calculate total pulses vectorized across 16k grids instantly
    auto total_pulses = base_pulses + (is_rod * incoming_bonus) + (outbound * ref_bounces);
    auto sum_pulses = total_pulses.sum({1, 2, 3}); 

    // Instead of efficiency, directly reward high pulse counts to force QuadRod usage.
    // E.g., 100 pulses on the board gives a +0.02 reward per step.
    torch::Tensor power_breadcrumb = (sum_pulses / 100.0f) * 0.05f;

    // Calculate Symmetry (Horizontal & Vertical)
    auto grid_f = grids.to(torch::kFloat32);
    auto is_solid = (1.0f - is_empty).squeeze(1); // Drop channel dim for grid comparison
    
    // Check if blocks match their flipped counterparts AND are solid blocks
    auto match_h = (grid_f == grid_f.flip({1})).to(torch::kFloat32) * is_solid;
    auto match_v = (grid_f == grid_f.flip({2})).to(torch::kFloat32) * is_solid;
    
    // Sum valid symmetric pairs and divide by total solid blocks to get a pure percentage
    auto total_solid = is_solid.sum({1, 2});
    auto sym_h_pct = match_h.sum({1, 2}) / (total_solid + 1e-5f);
    auto sym_v_pct = match_v.sum({1, 2}) / (total_solid + 1e-5f);
    torch::Tensor has_power = (sum_pulses > 0).to(torch::kFloat32);
    torch::Tensor symmetry_reward = (sym_h_pct + sym_v_pct) * 0.01f * has_power;

    // Tiny negative reward for every empty block to communicate that air is a waste of space.
    torch::Tensor air_penalty = is_empty.sum({1, 2, 3}) * -0.002f;

    // Combine Dense Rewards
    torch::Tensor rewards = power_breadcrumb + symmetry_reward + air_penalty;

    // =========================================================================
    // THE INSTANT THERMODYNAMIC REALITY CHECK
    // =========================================================================
    
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto opts_bool = torch::TensorOptions().dtype(torch::kBool).device(device);

    torch::Tensor out_rf = torch::zeros({num_envs}, opts_i64);
    torch::Tensor out_temp = torch::zeros({num_envs}, opts_i32);
    torch::Tensor d_melted = torch::zeros({num_envs}, opts_bool);

    KernelConfig k_config{
        Config.rf_per_pulse, Config.meltdown_temp, Config.vent_divisor, 
        Config.vent_base, Config.pipe_divisor, Config.pipe_base, Config.absorber_cooling
    };

    // Fire the heavy CUDA kernel EVERY step. (Blazing fast on 4096 envs)
    launch_gpu_batch_eval<W, H>(
        grids.data_ptr<uint8_t>(), num_envs, k_config,
        reinterpret_cast<long long*>(out_rf.data_ptr<int64_t>()), 
        reinterpret_cast<int*>(out_temp.data_ptr<int32_t>()), 
        d_melted.data_ptr<bool>()
    );

    // THE FIX: If it melts down on THIS step, wipe out the dense proxy rewards 
    // and replace them with a moderate penalty. Immediate feedback.
    rewards.masked_fill_(d_melted, -0.25f);

    // =========================================================================
    // SPARSE TERMINAL REWARD (Only runs on the final step)
    // =========================================================================

    if (is_done) {
        torch::Tensor rf_float = out_rf.to(torch::kFloat32);
        
        // Base linear scale (Target: 1,000,000 RF/t = 1.0)
        torch::Tensor rf_ratio = (rf_float / 1000000.0f).clamp(0.0f, 1.5f);

        torch::Tensor linear_reward = 10.0f * rf_ratio;

        torch::Tensor exponential_kicker = 10.0f * torch::pow(rf_ratio, 3.0f);

        torch::Tensor final_sim_reward = linear_reward + exponential_kicker;
        
        final_sim_reward.masked_fill_(out_rf == 0, -15.0f);

        // --- THE FIX: DEVASTATING MELTDOWN PENALTY ---
        // If it melts down, it loses all farmed dense rewards. No exceptions.
        final_sim_reward.masked_fill_(d_melted, -15.0f);

        // --- THE BALANCE: MASSIVE SURVIVAL BONUS ---
        // To prevent it from being terrified of the -15.0 penalty, 
        // we heavily reward finding any stable power configuration.
        torch::Tensor is_valid = (~d_melted).logical_and_(out_rf > 0);
        final_sim_reward += is_valid.to(torch::kFloat32) * 5.0f; 

        // Add the terminal simulation score
        rewards += final_sim_reward;
    }

    torch::Tensor dones = torch::full({num_envs}, is_done ? 1.0f : 0.0f, 
                                      torch::TensorOptions().dtype(torch::kFloat32).device(device));

    return {get_observations(), rewards, dones, out_rf, out_temp};
}

}; // namespace reactor_optimizer::rl