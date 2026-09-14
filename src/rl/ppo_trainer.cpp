// src/rl/ppo_trainer.cpp
#include "rl/ppo_trainer.hpp"
#include <iostream>

namespace reactor_optimizer::rl {

PPOTrainer::PPOTrainer(ActorCritic& model, float learning_rate, float clip, float v_coef, float ent_coef) 
    : clip_ratio(clip), value_coef(v_coef), entropy_coef(ent_coef) {
    optimizer = std::make_shared<torch::optim::Adam>(
        model->parameters(), 
        torch::optim::AdamOptions(learning_rate)
    );
}

void PPOTrainer::update(ActorCritic& model, RolloutBuffer& buffer) {
    // Dynamically grab dimensions.
    int h = buffer.observations.size(3);
    int w = buffer.observations.size(4);

    torch::Tensor obs_batch = buffer.observations.view({-1, 8, h, w});
    torch::Tensor act_batch = buffer.actions.view({-1});
    torch::Tensor old_log_probs_batch = buffer.log_probs.view({-1});
    torch::Tensor returns_batch = buffer.returns.view({-1});
    torch::Tensor adv_batch = buffer.advantages.view({-1});

    // Global advantage normalization
    adv_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std() + 1e-8f);

    int batch_size = obs_batch.size(0);
    int mini_batch_size = 32768;
    int epochs = 3;              // Standard PPO practice: review the data 4 times

    torch::Tensor sum_actor_loss = torch::zeros({1}, obs_batch.options());
    torch::Tensor sum_critic_loss = torch::zeros({1}, obs_batch.options());
    int updates = 0;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        // Generate a shuffled list of indices using the GPU
        torch::Tensor indices = torch::randperm(batch_size, torch::TensorOptions().dtype(torch::kLong).device(obs_batch.device()));

        for (int start = 0; start < batch_size; start += mini_batch_size) {
            int end = std::min(start + mini_batch_size, batch_size);
            
            // Slice out the random indices for this mini-batch
            torch::Tensor mb_indices = indices.slice(/*dim=*/0, start, end);

            // Grab the exact chunks of data from VRAM
            // Use index_select (much faster in C++) and force contiguous memory alignment
            // so the CUDA convolution kernels don't have to rearrange data on the fly
            torch::Tensor mb_obs = obs_batch.index_select(/*dim=*/0, mb_indices).contiguous();
            torch::Tensor mb_act = act_batch.index_select(0, mb_indices).contiguous();
            torch::Tensor mb_old_log_probs = old_log_probs_batch.index_select(0, mb_indices).contiguous();
            torch::Tensor mb_returns = returns_batch.index_select(0, mb_indices).contiguous();
            torch::Tensor mb_adv = adv_batch.index_select(0, mb_indices).contiguous();

            // 1. Forward Pass
            ActorCriticOutput out = model->forward(mb_obs);
            torch::Tensor new_probs = torch::softmax(out.action_logits, /*dim=*/-1);
            torch::Tensor new_action_probs = new_probs.gather(/*dim=*/1, mb_act.unsqueeze(-1)).squeeze(-1);
            torch::Tensor new_log_probs = torch::log(new_action_probs + 1e-8f); 

            // 2. Policy Ratio
            torch::Tensor ratio = torch::exp(new_log_probs - mb_old_log_probs);

            // 3. Clipped Actor Loss
            torch::Tensor surr1 = ratio * mb_adv;
            torch::Tensor surr2 = torch::clamp(ratio, 1.0f - clip_ratio, 1.0f + clip_ratio) * mb_adv;
            torch::Tensor actor_loss = -torch::min(surr1, surr2).mean();

            // 4. Critic Value Loss
            torch::Tensor values = out.state_value.squeeze(-1);
            torch::Tensor critic_loss = torch::nn::functional::mse_loss(values, mb_returns);

            // 5. Entropy Bonus 
            torch::Tensor entropy = -(new_probs * torch::log(new_probs + 1e-8f)).sum(/*dim=*/-1).mean();

            // 6. Total Loss Equation
            torch::Tensor total_loss = actor_loss + (value_coef * critic_loss) - (entropy_coef * entropy);

            // 7. Backpropagation on the tiny 4,096-item graph
            optimizer->zero_grad();      
            total_loss.backward();       
            torch::nn::utils::clip_grad_norm_(model->parameters(), /*max_norm=*/0.5); 
            optimizer->step();           

            // .detach() prevents it from accidentally saving the computational graph
            sum_actor_loss += actor_loss.detach();
            sum_critic_loss += critic_loss.detach();
            updates++;
        }
    }

    std::cout << "PPO Update | Actor Loss: " << (sum_actor_loss.item<float>() / updates) 
              << " | Critic Loss: " << (sum_critic_loss.item<float>() / updates) << std::endl;
}

}; // namespace reactor_optimizer::rl