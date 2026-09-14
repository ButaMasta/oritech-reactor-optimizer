// src/runners.hpp
#pragma once

#include <chrono>
#include <iostream>
#include <future>
#include <thread>
#include <span>
#include <vector>
#include <fstream>
#include <sstream>
#include <format>
#include <locale>
#include <string>

#include "core/reactor_util.hpp"
#include "core/batch_manager.hpp"
#include "traditional/branch_and_bound.hpp"
#include "traditional/simulated_annealing.hpp"
#include "rl/actor_critic.hpp"
#include "rl/reactor_gym.hpp"
#include "rl/rollout_buffer.hpp"
#include "rl/ppo_trainer.hpp"

namespace reactor_optimizer::runners {

using core::BlockType;
using core::ReactorConfig;
using core::ReactorState;
using core::Coord;

struct CommaNumPunct : std::numpunct<char> {
protected:
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\03"; }
};

template <size_t W, size_t H, ReactorConfig Config = ReactorConfig{}>
ReactorState<W, H, Config> run_branch_and_bound(std::span<const BlockType> allowed_blocks) {
    ReactorState<W, H, Config> current_reactor;
    ReactorState<W, H, Config> absolute_best_reactor;
    
    core::BestStats best_stats;
    core::BatchManager<W, H, Config> batch_manager(best_stats, absolute_best_reactor);

    std::cout << "Generating Spiral Placement Order for " << W << "x" << H << "..." << std::endl;
    std::vector<Coord> spiral = ReactorState<W, H, Config>::generate_spiral_order();
    
    std::vector<int> current_path(W * H, 0);
    unsigned long long nodes_evaluated = 0;

    auto start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Starting Hybrid CPU/GPU Branch and Bound..." << std::endl;
    
    traditional::branch_and_bound(0, spiral, current_reactor, batch_manager, current_path, nodes_evaluated, allowed_blocks);
    batch_manager.flush_to_gpu(); // CRITICAL: Flush remaining queue

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "\r\033[K--- B&B Search Exhausted in " << duration.count() << "ms ---" << std::endl;
    std::cout << "Total Nodes Evaluated: " << nodes_evaluated << std::endl;
    std::cout << "Proven Max RF/t: " << best_stats.rf << std::endl;
    std::cout << "Kept Reactor Temp: " << best_stats.temp << " C\n" << std::endl;

    return absolute_best_reactor;
}

template <size_t W, size_t H, ReactorConfig Config = ReactorConfig{}>
ReactorState<W, H, Config> run_simulated_annealing(std::span<const BlockType> allowed_blocks, unsigned int threads = (std::thread::hardware_concurrency() - 4)) {
    unsigned int num_threads = threads;
    if (num_threads == 0) num_threads = 8; // Fallback

    std::cout << "Launching " << num_threads << " parallel Simulated Annealing threads..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    std::vector<std::future<ReactorState<W, H, Config>>> futures;
    for (unsigned int i = 0; i < num_threads; ++i) {
        bool is_proxy_thread = (i == 0);
        int current_seed = 9481 + i;
        
        // Wrap the call in a lambda for a perfectly clean thread launch
        futures.push_back(std::async(std::launch::async, [current_seed, is_proxy_thread, allowed_blocks]() {
            return traditional::optimize_layout<W, H, Config>(current_seed, is_proxy_thread, allowed_blocks);
        }));
    }

    ReactorState<W, H, Config> absolute_best_reactor;
    long long global_best_rf = -1;

    for (unsigned int i = 0; i < num_threads; ++i) {
        ReactorState<W, H, Config> thread_result = futures[i].get();
        auto stats = thread_result.simulate_to_equilibrium();
        
        if (!stats.melted_down && stats.rf_per_tick > global_best_rf) {
            global_best_rf = stats.rf_per_tick;
            absolute_best_reactor = thread_result;
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "\n--- SA Optimization Complete in " << duration.count() << "ms ---" << std::endl;
    std::cout << "Max Optimized RF/t: " << global_best_rf << "\n" << std::endl;

    return absolute_best_reactor;
}

template <size_t W, size_t H, core::ReactorConfig Config>
inline void run_ppo_training(int num_envs = 1000, int num_generations = 500) {
    std::cout << "Initializing PPO environment..." << std::endl;
    
    // Device selection.
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        std::cout << "CUDA detected. Running on GPU." << std::endl;
        device = torch::Device(torch::kCUDA);
        at::globalContext().setUserEnabledCuDNN(true);
        at::globalContext().setBenchmarkCuDNN(true);
    } else {
        std::cout << "CUDA not found. Defaulting to CPU." << std::endl;
    }
    
    rl::ActorCritic model(8, 8);
    // Push model to device.
    model->to(device);
    
    rl::VectorEnvManager<W, H, Config> env_manager(num_envs, device);
    
    // Fixed episode length for Iterative Refinement.
    int num_steps = env_manager.get_episode_steps();

    // Pass device to buffer.
    rl::RolloutBuffer buffer(num_steps, num_envs, W, H, device);
    rl::PPOTrainer trainer(
        model, 
        /*Learning Rate*/ 3e-4f, 
        /*Clip Ratio*/    0.2f,
        /*Value Coef*/    0.5f,
        /*Entropy Coef*/  0.08f
    ); 

    std::cout << "Starting PPO Training for " << num_generations << " generations...\n" << std::endl;
    float historical_best_reward = -9999.0f;
    float initial_entropy = trainer.get_entropy();
    float min_entropy = 0.01f;
    float initial_lr = trainer.get_starting_learning_rate();
    float min_lr = 1e-5f;
    int cycle_length = num_generations / 5;

    for (int gen = 1; gen <= num_generations; ++gen) {
        auto gen_start = std::chrono::high_resolution_clock::now();

        // Current cycle progress.
        float cycle_progress = static_cast<float>((gen - 1) % cycle_length) / static_cast<float>(cycle_length);

        // Use a Cosine curve to decay smoothly, then instantly restart
        float cosine_decay = 0.5f * (1.0f + std::cos(M_PI * cycle_progress));
        
        // Learning rate decay.
        float current_lr = min_lr + ((initial_lr - min_lr) * cosine_decay);
        trainer.set_learning_rate(current_lr);

        // Entropy Decay.
        float current_entropy = min_entropy + ((initial_entropy - min_entropy) * cosine_decay);
        trainer.set_entropy(current_entropy);


        // Reset envs on CPU then move to GPU.
        torch::Tensor obs = env_manager.reset_all().to(device);

        torch::Tensor episode_rewards = torch::zeros({num_envs}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
        
        float total_batch_reward = 0.0f;
        float max_env_reward = -9999.0f;
        bool max_env_reward_stable = false;
        int stable_reactors = 0;
        int best_env_idx = -1;

        // Phase 1: Play the game and collect data
        auto p1_start = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < num_steps; ++step) {
            torch::NoGradGuard no_grad;

            rl::ActorCriticOutput out = model->forward(obs);

            torch::Tensor probs = torch::softmax(out.action_logits, /*dim=*/-1);
            torch::Tensor actions = torch::multinomial(probs, /*num_samples=*/1).squeeze(-1);
            
            torch::Tensor action_probs = probs.gather(/*dim=*/1, actions.unsqueeze(-1)).squeeze(-1);
            torch::Tensor log_probs = torch::log(action_probs + 1e-8f);

            // step envs on GPU.
            auto [next_obs, rewards, dones, step_rf, step_temp] = env_manager.step_all(actions);

            episode_rewards += rewards;

            buffer.insert(obs, actions, log_probs, out.state_value.squeeze(-1), rewards, dones);
            obs = next_obs;

            // Track metrics on the final step (when the simulation actually fires)
            if (step == num_steps - 1) {
                torch::Tensor final_rf_cpu = step_rf.cpu();
                torch::Tensor final_temp_cpu = step_temp.cpu();
                torch::Tensor ep_rewards_cpu = episode_rewards.cpu(); 

                auto rf_acc = final_rf_cpu.template accessor<int64_t, 1>();
                auto temp_acc = final_temp_cpu.template accessor<int32_t, 1>();
                auto rewards_acc = ep_rewards_cpu.template accessor<float, 1>();

                for (int i = 0; i < num_envs; ++i) {
                    float r = rewards_acc[i];
                    total_batch_reward += r;
                    bool stable = (temp_acc[i] < Config.meltdown_temp && rf_acc[i] > 0);
                    if (stable) {
                        stable_reactors++;
                    }

                    if (r > max_env_reward) {
                        max_env_reward = r;
                        max_env_reward_stable = stable;
                        best_env_idx = i;
                    }
                }

                // --- NEW: Print if we hit a new all-time high score ---
                if (max_env_reward_stable && max_env_reward > historical_best_reward && max_env_reward > 0.0f) {
                    historical_best_reward = max_env_reward;
                    
                    // Build the layout string in memory first
                    std::stringstream pb_stream;
                    // Inject the comma formatting
                    pb_stream.imbue(std::locale(pb_stream.getloc(), new CommaNumPunct));
                    
                    pb_stream << "PB Reward:    " << historical_best_reward << "\n";
                    pb_stream << "Generation:   " << gen << "\n";
                    pb_stream << "Power Output: " << rf_acc[best_env_idx] << " RF/t\n";
                    pb_stream << "Core Temp:    " << temp_acc[best_env_idx] << " C\n\n";
                    
                    torch::Tensor obs_cpu = obs.cpu(); 
                    auto obs_acc = obs_cpu.template accessor<float, 4>();
                    
                    for (int y = 0; y < static_cast<int>(H); ++y) {
                        for (int x = 0; x < static_cast<int>(W); ++x) {
                            char block_char = '.';
                            
                            for (int c = 0; c < 8; ++c) {
                                if (obs_acc[best_env_idx][c][y][x] > 0.5f) {
                                    switch(c) {
                                        case 1: block_char = '1'; break;
                                        case 2: block_char = '2'; break;
                                        case 3: block_char = '4'; break;
                                        case 4: block_char = 'R'; break;
                                        case 5: block_char = 'P'; break;
                                        case 6: block_char = 'V'; break;
                                        case 7: block_char = 'A'; break;
                                        default: block_char = '.'; break;
                                    }
                                    break; 
                                }
                            }
                            pb_stream << "[ " << block_char << " ] ";
                        }
                        pb_stream << "\n";
                    }
                    pb_stream << "\n";

                    // 1. Output to the terminal with green color formatting
                    std::cout << "\n\033[32m" << pb_stream.str() << "\033[0m" << std::endl;

                    // 2. Overwrite the file on disk with the raw text
                    std::ofstream outfile("/home/buta/Projects/oritech-reactor-optimizer/schematics/best_reactor.txt", std::ios::trunc);
                    if (outfile.is_open()) {
                        outfile << pb_stream.str();
                        outfile.close();
                    } else {
                        std::cerr << "Warning: Could not open best_reactor.txt for writing.\n";
                    }
                }
            }
        }
        auto p1_end = std::chrono::high_resolution_clock::now();
        float p1_time = std::chrono::duration<float, std::milli>(p1_end - p1_start).count();

        // Phase 2: Bootstrap the final value for GAE
        auto p2_start = std::chrono::high_resolution_clock::now();
        torch::Tensor next_value;
        {
            torch::NoGradGuard no_grad;
            next_value = model->forward(obs).state_value.squeeze(-1);
        }

        buffer.compute_returns_and_advantage(next_value);
        auto p2_end = std::chrono::high_resolution_clock::now();
        float p2_time = std::chrono::duration<float, std::milli>(p2_end - p2_start).count();

        // Phase 3: Update
        auto p3_start = std::chrono::high_resolution_clock::now();
        trainer.update(model, buffer);
        buffer.reset();
        auto p3_end = std::chrono::high_resolution_clock::now();
        float p3_time = std::chrono::duration<float, std::milli>(p3_end - p3_start).count();

        // Print generation statistics
        float avg_reward = total_batch_reward / num_envs;
        auto gen_end = std::chrono::high_resolution_clock::now();
        float total_time = std::chrono::duration<float, std::milli>(gen_end - gen_start).count();
        std::cout << "Gen " << gen 
                  << " | Avg Reward: " << avg_reward 
                  << " | Max Reward: " << max_env_reward 
                  << " | Stable Reactors: " << stable_reactors << "/" << num_envs 
                  << "\nTotal Time: " << total_time << "ms\n"
                  << "  Step:     " << p1_time << "ms\n"
                  << "  GAE:      " << p2_time << "ms\n"
                  << "  Update:   " << p3_time << "ms\n" 
                  << "-------------------------------------------------------------------------------------" << std::endl;
    }
}

} // namespace reactor_optimizer::runners