// src/rl/rollout_buffer.cpp
#include "rl/rollout_buffer.hpp"

namespace reactor_optimizer::rl {

RolloutBuffer::RolloutBuffer(int steps, int envs, int w, int h, torch::Device device) 
    : max_steps(steps), num_envs(envs), current_step(0) {

    // Allocate directly on GPU.
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto long_options = torch::TensorOptions().dtype(torch::kInt64).device(device);

    observations = torch::zeros({max_steps, num_envs, 8, h, w}, options);
    actions      = torch::zeros({max_steps, num_envs}, long_options);
    log_probs    = torch::zeros({max_steps, num_envs}, options);
    values       = torch::zeros({max_steps, num_envs}, options);
    rewards      = torch::zeros({max_steps, num_envs}, options);
    
    // We store 'dones' as floats (1.0 or 0.0) to make the Advantage math easier later
    dones        = torch::zeros({max_steps, num_envs}, options); 

    advantages   = torch::zeros({max_steps, num_envs}, options);
    returns      = torch::zeros({max_steps, num_envs}, options);
}

void RolloutBuffer::insert(torch::Tensor obs, torch::Tensor act, torch::Tensor log_p, 
            torch::Tensor val, torch::Tensor rew, torch::Tensor done) {
    
    observations[current_step] = obs;
    actions[current_step]      = act;
    log_probs[current_step]    = log_p;
    values[current_step]       = val;
    rewards[current_step]      = rew;
    dones[current_step]        = done;
    
    current_step++;
}

void RolloutBuffer::compute_returns_and_advantage(torch::Tensor last_value, float gamma, float gae_lambda) {
    // NEW: Use the 'rewards' tensor's options to guarantee it allocates on the exact same device (CUDA)
    torch::Tensor last_gae_lam = torch::zeros({num_envs}, rewards.options());

    // Stepping backwards across all steps.
    for (int step = max_steps - 1; step >= 0; --step) {

        // Determine next value.
        torch::Tensor next_non_terminal = 1.0f - dones[step];
        torch::Tensor next_value = (step == max_steps - 1) ? last_value : values[step + 1];

        // Calculate temporal difference error.
        torch::Tensor delta = rewards[step] + gamma * next_value * next_non_terminal - values[step];

        // Compute advantage using decay formula.
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam;
        advantages[step] = last_gae_lam;
    }

    // Return the computed advantage plus the original estimate.
    returns = advantages + values;
}

}; // namespace reactor_optimizer::rl