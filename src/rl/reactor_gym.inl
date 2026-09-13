// src/rl/reactor_gym.inl
namespace reactor_optimizer::rl {

template <size_t W, size_t H, core::ReactorConfig Config>
VectorEnvManager<W, H, Config>::VectorEnvManager(int count, torch::Device dev) 
    : num_envs(count), device(dev), current_step(0) { reset_all(); }

template <size_t W, size_t H, core::ReactorConfig Config>
torch::Tensor VectorEnvManager<W, H, Config>::get_observations() {
    using namespace torch::indexing;
    auto obs = torch::zeros({num_envs, 9, H, W}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    
    // Vectorized one-hot encoding for the 8 block channels
    for (int c = 0; c < 8; ++c) {
        obs.index_put_({Slice(), c, Slice(), Slice()}, (grids == c).to(torch::kFloat32));
    }
    
    if (current_step < (W * H)) {
        obs.index_put_({Slice(), 8, static_cast<int64_t>(current_step / W), static_cast<int64_t>(current_step % W)}, 1.0f);
    }
    return obs;
}

template <size_t W, size_t H, core::ReactorConfig Config>
torch::Tensor VectorEnvManager<W, H, Config>::reset_all() {
    current_step = 0;
    grids = torch::zeros({num_envs, H, W}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    return get_observations();
}

template <size_t W, size_t H, core::ReactorConfig Config>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> VectorEnvManager<W, H, Config>::step_all(torch::Tensor actions) {
    using namespace torch::indexing;

    // 1. PLACE BLOCKS IN VRAM INSTANTLY
    grids.index_put_({Slice(), static_cast<int64_t>(current_step / W), static_cast<int64_t>(current_step % W)}, actions.to(torch::kUInt8));
    current_step++;

    bool is_done = (current_step == (W * H));

    // 2. IMMEDIATE DENSE REWARDS
    torch::Tensor rewards = torch::where(actions == static_cast<int64_t>(core::BlockType::Empty), 
                                         torch::tensor(-0.01f, device), 
                                         torch::tensor(0.01f, device));
    
    torch::Tensor dones = torch::full({num_envs}, is_done ? 1.0f : 0.0f, 
                                      torch::TensorOptions().dtype(torch::kFloat32).device(device));
    
    torch::Tensor out_rf = torch::zeros({num_envs}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    torch::Tensor out_temp = torch::zeros({num_envs}, torch::TensorOptions().dtype(torch::kInt32).device(device));

    // 3. FINAL GPU SIMULATION
    if (is_done) {
        auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
        auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
        auto opts_bool = torch::TensorOptions().dtype(torch::kBool).device(device);

        torch::Tensor d_rf = torch::zeros({num_envs}, opts_i64);
        torch::Tensor d_temp = torch::zeros({num_envs}, opts_i32);
        torch::Tensor d_melted = torch::zeros({num_envs}, opts_bool);

        KernelConfig k_config{
            Config.rf_per_pulse, Config.meltdown_temp, Config.vent_divisor, 
            Config.vent_base, Config.pipe_divisor, Config.pipe_base, Config.absorber_cooling
        };

        // grids is already a contiguous [envs, W, H] array in VRAM
        launch_gpu_batch_eval<W, H>(
            grids.data_ptr<uint8_t>(),
            num_envs, k_config,
            reinterpret_cast<long long*>(d_rf.data_ptr<int64_t>()), 
            reinterpret_cast<int*>(d_temp.data_ptr<int32_t>()), 
            d_melted.data_ptr<bool>()
        );

        out_rf = d_rf;
        out_temp = d_temp;

        // 1. Convert to float and apply linear scaling
        torch::Tensor rf_float = d_rf.to(torch::kFloat32);
        torch::Tensor temp_float = d_temp.to(torch::kFloat32);
        
        torch::Tensor final_rewards = (rf_float / 800000.0f).clamp(/*min=*/0.0f, /*max=*/3.0f);

        // 2. Harsh penalty for producing zero RF (wasted time/resources)
        final_rewards.masked_fill_(d_rf == 0, -1.0f);

        // 3. Shaped Meltdown Penalty
        // Calculate how far over the limit we went (0.0 = barely melted, 1.0 = wildly overheated)
        float melt_limit = static_cast<float>(Config.meltdown_temp);
        torch::Tensor overheat_ratio = ((temp_float - melt_limit) / melt_limit).clamp(/*min=*/0.0f, /*max=*/1.0f);
        
        // Base penalty of -0.2, scaling down to -1.0 based on severity
        torch::Tensor meltdown_penalty = -0.2f - (overheat_ratio * 0.8f);
        
        // If it melted down, apply the penalty but let it keep 30% of its RF reward 
        // to encourage exploring high-yield blocks like QuadRods.
        final_rewards = torch::where(d_melted, (final_rewards * 0.3f) + meltdown_penalty, final_rewards);

        // 4. Survival Bonus
        torch::Tensor is_valid = (~d_melted).logical_and_(d_rf > 0);
        final_rewards += is_valid.to(torch::kFloat32) * 0.1f;

        rewards += final_rewards;
    }

    return {get_observations(), rewards, dones, out_rf, out_temp};
}

}; // namespace reactor_optimizer::rl