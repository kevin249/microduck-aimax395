"""在保持起跑输出的前提下扩宽 MOZI 514 维策略。"""

import argparse
from hashlib import file_digest
from pathlib import Path

import torch

from tiny_sonic.mozi_mocap_train import (LOCAL_OBS, LOCAL_PROPRIO, ROUTE_ERROR_DIM, ROUTE_ERROR_LAYOUT,
                                      WIDE_ROUTE_ERROR_LAYOUT, agent_factory)


def channel_mapping(old_size, new_size, generator):
    return torch.cat((torch.arange(old_size), torch.randint(old_size, (new_size-old_size,), generator=generator)))


def expand_stack(source, result, template, name, depth, inputs, generator):
    """复制隐藏神经元，将后继层权重按副本数拆分并加入组内零和扰动。"""
    for layer in range(depth):
        key = f"actor.{name}.{2*layer}"
        weight, bias = source[key + ".weight"], source[key + ".bias"]
        outputs = channel_mapping(len(bias), len(template[key + ".bias"]), generator)
        count = torch.bincount(inputs, minlength=weight.shape[1])[inputs]
        widened = weight[outputs][:, inputs].double() / count
        noise = torch.randn(widened.shape, dtype=widened.dtype, generator=generator) * .001
        group_mean = noise.new_zeros((len(outputs), weight.shape[1]))
        group_mean.index_add_(1, inputs, noise)
        widened += noise - group_mean[:, inputs] / count
        result[key + ".weight"] = widened.to(weight.dtype)
        result[key + ".bias"] = bias[outputs].clone()
        inputs = outputs
    return inputs


def widen_agent(source):
    obs_size = LOCAL_OBS + ROUTE_ERROR_DIM
    generator = torch.Generator().manual_seed(421)
    narrow = agent_factory(ROUTE_ERROR_LAYOUT, obs_size)().eval()
    narrow.load_state_dict(source)
    wide = agent_factory(WIDE_ROUTE_ERROR_LAYOUT, obs_size)().eval()
    template = wide.state_dict()
    result = source.copy()
    proprio_width = LOCAL_PROPRIO + ROUTE_ERROR_DIM
    prop = expand_stack(source, result, template, "prop", 3, torch.arange(proprio_width), generator)
    motion = expand_stack(source, result, template, "motion", 3, torch.arange(obs_size-proprio_width), generator)
    old_prop_features = source["actor.prop.4.bias"].numel()
    expand_stack(source, result, template, "decoder", 4, torch.cat((prop, motion+old_prop_features)), generator)
    wide.load_state_dict(result)
    observation = torch.randn(128, obs_size, generator=generator) * 2.
    with torch.inference_mode():
        expected, actual = narrow.actor(observation), wide.actor(observation)
        torch.testing.assert_close(expected, actual, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(narrow.value(observation), wide.value(observation), atol=0., rtol=0.)
    return result, float((expected-actual).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = torch.load(args.source, weights_only=True, map_location="cpu")
    if state["layout"] != ROUTE_ERROR_LAYOUT:
        raise ValueError("需要现有的 514 维非加宽策略检查点")
    expanded, error = widen_agent(state["agent"])
    with args.source.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    with args.output.open("xb") as output:
        torch.save(dict(layout=WIDE_ROUTE_ERROR_LAYOUT, clips_sha256=state["clips_sha256"], agent=expanded,
                        imitation_rounds=state.get("imitation_rounds", 0), source_sha256=checksum), output)
    count = sum(value.numel() for key, value in expanded.items() if key.startswith("actor."))
    print(f"actor_params={count} max_initial_output_diff={error:.3g} source_sha256={checksum}")


if __name__ == "__main__":
    main()
