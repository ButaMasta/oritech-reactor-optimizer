// src/rl/actor_critic.cpp
#include "actor_critic.hpp"

namespace reactor_optimizer::rl {

ActorCriticImpl::ActorCriticImpl(int in_channels, int num_block_types) {
    // Shared feature extraction (keeps spatial dimensions intact)
    conv1 = register_module("conv1", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(in_channels, 32, 3).padding(1)));
    
    conv2 = register_module("conv2", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(32, 64, 3).padding(1)));

    // Actor: 1x1 convolution mapping 64 features down to the 8 block types
    actor_head = register_module("actor_head", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(64, num_block_types, 1)));

    // Critic: Pool the spatial dimensions away, then calculate a single value
    critic_pool = register_module("critic_pool", torch::nn::AdaptiveAvgPool2d(
        torch::nn::AdaptiveAvgPool2dOptions({1, 1})));
        
    critic_fc = register_module("critic_fc", torch::nn::Linear(64, 1));
}

ActorCriticOutput ActorCriticImpl::forward(torch::Tensor x) {
    x = torch::relu(conv1->forward(x));
    x = torch::relu(conv2->forward(x));

    // ACTOR PATH
    torch::Tensor logits_2d = actor_head->forward(x); // Shape: [Batch, 8, H, W]
    torch::Tensor logits = logits_2d.flatten(1);      // Shape: [Batch, 8 * H * W]

    // CRITIC PATH
    torch::Tensor pooled = critic_pool->forward(x);   // Shape: [Batch, 64, 1, 1]
    torch::Tensor val = critic_fc->forward(pooled.flatten(1)); // Shape: [Batch, 1]

    return {logits, val};
}

}; // namespace reactor_optimizer::rl