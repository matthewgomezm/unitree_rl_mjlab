// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "onnxruntime_cxx_api.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace isaaclab
{

class Algorithms
{
public:
    virtual ~Algorithms() = default;

    virtual std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs) = 0;

    // Clear any internal policy state (e.g. RNN memory). Called on env reset.
    virtual void reset() {}

    std::vector<float> get_action()
    {
        std::lock_guard<std::mutex> lock(act_mtx_);
        return action;
    }

    std::vector<float> action;
protected:
    std::mutex act_mtx_;
};

// Runs an ONNX policy. Output 0 is the action.
// Recurrent policies are supported: every input named "<x>_in" that has a matching
// output "<x>_out" (e.g. rsl_rl's h_in/h_out, c_in/c_out) is treated as hidden
// state. It starts at zero, is fed back from the previous step's output, and is
// zeroed again by reset(). Such inputs are not read from the observations.
class OrtRunner : public Algorithms
{
public:
    OrtRunner(std::string model_path)
    {
        // Init Model
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onnx_model");
        session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);

        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);

        for (size_t i = 0; i < session->GetInputCount(); ++i) {
            Ort::TypeInfo input_type = session->GetInputTypeInfo(i);
            input_shapes.push_back(input_type.GetTensorTypeAndShapeInfo().GetShape());
            auto input_name = session->GetInputNameAllocated(i, allocator);
            input_names.push_back(input_name.release());
        }

        for (auto& shape : input_shapes) {
            size_t size = 1;
            for (auto& dim : shape) {
                if (dim < 0) dim = 1;  // dynamic (batch) dims: run one env
                size *= dim;
            }
            input_sizes.push_back(size);
        }

        for (size_t i = 0; i < session->GetOutputCount(); ++i) {
            auto output_name = session->GetOutputNameAllocated(i, allocator);
            output_names.push_back(output_name.release());
        }

        // Pair recurrent state inputs "<x>_in" with outputs "<x>_out"
        for (size_t i = 0; i < input_names.size(); ++i) {
            const std::string in_name(input_names[i]);
            if (in_name.size() < 3 || in_name.compare(in_name.size() - 3, 3, "_in") != 0) continue;
            const std::string out_name = in_name.substr(0, in_name.size() - 3) + "_out";
            for (size_t j = 0; j < output_names.size(); ++j) {
                if (out_name == output_names[j]) {
                    state_inputs.push_back({i, j, std::vector<float>(input_sizes[i], 0.0f)});
                    break;
                }
            }
        }
        if (!state_inputs.empty()) {
            std::cout << "[OrtRunner] Recurrent policy, state inputs:";
            for (const auto& s : state_inputs) std::cout << " " << input_names[s.input_idx];
            std::cout << std::endl;
        }

        // Get action output shape
        Ort::TypeInfo output_type = session->GetOutputTypeInfo(0);
        output_shape = output_type.GetTensorTypeAndShapeInfo().GetShape();
        action.resize(output_shape[1]);
    }

    void reset() override
    {
        for (auto& s : state_inputs) std::fill(s.value.begin(), s.value.end(), 0.0f);
    }

    std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs)
    {
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

        // Recurrent state inputs come from the runner itself, the rest from obs
        for (const auto& s : state_inputs) {
            obs[input_names[s.input_idx]] = s.value;
        }

        // make sure all input names are in obs
        for (size_t i = 0; i < input_names.size(); ++i) {
            const auto it = obs.find(input_names[i]);
            if (it == obs.end()) {
                throw std::runtime_error("Input name " + std::string(input_names[i]) + " not found in observations.");
            }
            if (it->second.size() != static_cast<size_t>(input_sizes[i])) {
                throw std::runtime_error("Input " + std::string(input_names[i]) + " has size " +
                    std::to_string(it->second.size()) + ", model expects " + std::to_string(input_sizes[i]) + ".");
            }
        }

        // Create input tensors
        std::vector<Ort::Value> input_tensors;
        for(size_t i(0); i<input_names.size(); ++i)
        {
            const std::string name_str(input_names[i]);
            auto& input_data = obs.at(name_str);
            auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_sizes[i], input_shapes[i].data(), input_shapes[i].size());
            input_tensors.push_back(std::move(input_tensor));
        }

        // Run the model (all outputs, so recurrent state comes back too)
        auto output_tensors = session->Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(), output_names.data(), output_names.size());

        // Carry recurrent state to the next step
        for (auto& s : state_inputs) {
            const float* src = output_tensors[s.output_idx].GetTensorMutableData<float>();
            std::memcpy(s.value.data(), src, s.value.size() * sizeof(float));
        }

        // Copy output data
        auto floatarr = output_tensors.front().GetTensorMutableData<float>();
        std::lock_guard<std::mutex> lock(act_mtx_);
        std::memcpy(action.data(), floatarr, output_shape[1] * sizeof(float));
        return action;
    }

private:
    struct StateInput {
        size_t input_idx;
        size_t output_idx;
        std::vector<float> value;
    };

    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<const char*> input_names;
    std::vector<const char*> output_names;

    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int64_t> input_sizes;
    std::vector<int64_t> output_shape;
    std::vector<StateInput> state_inputs;
};
};
