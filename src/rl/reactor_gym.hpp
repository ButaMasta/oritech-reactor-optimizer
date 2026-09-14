// src/rl/reactor_gym.hpp
#pragma once
#include "core/reactor_util.hpp"
#include "core/cuda/reactor_kernel.cuh"
#include <torch/torch.h>
#include <vector>
#include <cstdint>

namespace reactor_optimizer::rl {

using core::ReactorState;
using core::ReactorConfig;
using core::BlockType;

struct StepResult {
    torch::Tensor observation;
    float reward;
    bool done;
};

template <size_t W, size_t H, ReactorConfig Config>
class VectorEnvManager {
private:
    int num_envs;
    int current_step;
    const int MAX_EPISODE_STEPS = 50; // 50 edits per episode.

    torch::Device device;

    torch::Tensor grids;

    torch::Tensor get_observations();

public:
    VectorEnvManager(int count, torch::Device dev);

    // Wipes all environments and returns a stacked tensor of shape [Num_Envs, 8, 5, 5]
    torch::Tensor reset_all();

    // Takes a tensor of actions [Num_Envs] and returns stacked results
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> step_all(torch::Tensor actions);

    int get_episode_steps() const {
        return MAX_EPISODE_STEPS;
    }
};

}; // namespace reactor_optimizer::rl

#include "reactor_gym.inl"