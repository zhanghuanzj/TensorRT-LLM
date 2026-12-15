# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Analyze Nsight Systems traces using host launch correlation and Nsight Compute's SM model."""

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def write_csv(path, items):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def merged(intervals):
    # Half-open busy intervals. Overlapped streams must count only once.
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def seconds(intervals):
    return sum(b - a for a, b in merged(intervals)) / 1e9


def occupancy_fn(root, gpu):
    sys.path.insert(0, str(root / "extras/python"))
    import ncu_occupancy as occ

    calc = occ.OccupancyCalculator(8, 0)
    if gpu["maxShmemPerSm"] != occ.get_gpu_data(8, 0)["smem_per_sm"] or "A100" not in gpu["name"]:
        raise ValueError("This model only handles A100")

    def predict(threads, regs, smem, grid, carve=0):
        params = occ.OccupancyParameters(
            threads_per_block=threads,
            registers_per_thread=regs,
            shared_mem_per_block=smem,
            shared_mem_size=carve or gpu["maxShmemPerSm"],
            num_block_barriers=1,
        )
        util = calc.get_resource_utilization(params)
        limiters = ",".join(k.name for k in calc.get_occupancy_limiters(params))
        blocks = util["allocated_blocks"]
        return dict(
            theoretical_occupancy_pct=calc.get_sm_occupancy(params),
            blocks_per_sm=blocks,
            limiters=limiters,
            waves=grid / (blocks * gpu["smCount"]) if blocks else None,
        )

    return predict


def tag_launches(ranges, launches):
    """Assign innermost NVTX labels by CPU thread at enqueue, not CUDA start time."""
    tags = {}
    for tid, events in launches.items():
        stack = []
        labels = sorted(ranges[tid], key=lambda item: (item[0], -item[1]))
        i = 0
        for t, corr in sorted(events):
            while i < len(labels) and labels[i][0] <= t:
                stack.append(labels[i])
                i += 1
            stack = [v for v in stack if v[1] > t]
            if stack:
                tag = {label.split("/", 1)[0]: label.split("/", 1)[1] for _, _, label in stack}
                tags[(tid & ~0xFFFFFF, corr)] = tag
    return tags


def distribution(data):
    return dict(
        count=len(data),
        total_s=sum(data) / 1e9,
        mean_ms=sum(data) / len(data) / 1e6,
        median_ms=median(data) / 1e6,
        p95_ms=sorted(data)[(95 * len(data) - 1) // 100] / 1e6,
    )


def analyze(db, out, ncu_root):
    meta = json.loads((db.with_suffix("") / "capture.json").read_text())
    run = next(d for d in meta["runs"] if d["label"] == "measure1")
    c = sqlite3.connect(":memory:")
    source = sqlite3.connect("file:" + str(db.resolve()) + "?mode=ro", uri=True)
    source.backup(c)
    source.close()
    c.row_factory = sqlite3.Row
    gpu = dict(c.execute("select * from TARGET_INFO_GPU where id=0").fetchone())
    calc = occupancy_fn(ncu_root, gpu)
    names = dict(c.execute("select id,value from StringIds"))
    [(begin, finish)] = c.execute("select start,end from NVTX_EVENTS where text='request/measure1'")
    wall = (finish - begin) / 1e9
    if abs(wall - run["wall_s"]) > 0.05:
        raise ValueError("Missing host range")
    ranges = defaultdict(list)
    blocks, stage_wall = Counter(), {}
    for a, b, tid, text in c.execute(
        "select start,end,globalTid,text from NVTX_EVENTS where start>=? and end<=?",
        (begin, finish),
    ):
        if not text or not text.startswith(("stage/", "op/", "block/", "cache/")):
            continue
        ranges[tid].append((a, b, text))
        if text.startswith("block/"):
            blocks[text.split("/")[1]] += 1
        if text.startswith("stage/"):
            stage_wall[text.split("/")[1]] = [(a - begin) / 1e9, (b - begin) / 1e9]
    counts = run["telemetry"]["trtllm"]["counts"]
    if (
        sum(blocks.values()) != counts["v2_block"]
        or blocks["sparse"] != counts.get("sage_sparse", 0)
        or "MiniMaxH3DecodingStage" not in stage_wall
    ):
        raise ValueError(f"Incomplete stage coverage {blocks} {list(stage_wall)}")
    launches, api = defaultdict(list), defaultdict(list)
    cpu, api_by_key = [], {}
    for a, b, tid, corr, name in c.execute(
        "select start,end,globalTid,correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and start<?",
        (begin, finish),
    ):
        launches[tid].append((a, corr))
        api[names[name]].append(b - a)
        cpu.append((a, b, names[name]))
        api_by_key[tid & ~0xFFFFFF, corr] = (a, b)
    tags = tag_launches(ranges, launches)
    ops, stages, by_step, by_kernel = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    intervals = []
    by_mode = defaultdict(list)
    details = []
    total = 0
    name_to_op = {"quantize_int8_rowwise_convrot64_kernel": "convrot_5376"}
    for k in c.execute(
        "select * from CUPTI_ACTIVITY_KIND_KERNEL where end>? and start<? order by start",
        (begin, finish),
    ):
        a, b = max(begin, k["start"]), min(finish, k["end"])
        dt = b - a
        total += dt
        intervals.append((a, b))
        tag = tags.get((k["globalPid"], k["correlationId"]), {})
        stage = tag.get("stage", "other").removeprefix("MiniMaxH3").removesuffix("Stage")
        name = names[k["shortName"]]
        op = tag.get("op", "other")
        if "block" in tag:
            mode, step, layer = tag["block"].split("/")
            by_step[int(step), mode].append(dt)
            by_mode[mode].append(dt)
            if op in ("full_attn", "sparse_attn") and name != "qk_int_sv_f16_attn_kernel":
                op = op + "_prep"
            elif op in ("qkv", "fc1"):
                op = name_to_op.get(name, op)
        else:
            mode = "outside"
            op = stage
        stages[stage].append(dt)
        ops[op].append(dt)
        shape = tuple(k[f"grid{i}"] for i in "XYZ") + tuple(k[f"block{i}"] for i in "XYZ")
        dims = (
            k["registersPerThread"],
            k["staticSharedMemory"] + k["dynamicSharedMemory"],
            k["sharedMemoryExecuted"],
        )
        key = (op, k["demangledName"], name, shape, dims)
        by_kernel[key].append(dt)
        details.append((a, b, op, name))
    if (
        not intervals
        or len(ops["full_attn"]) != blocks["full"]
        or len(ops["sparse_attn"]) != blocks["sparse"]
    ):
        raise RuntimeError(
            f"Check CUDA to NVTX correlation {blocks} {len(ops['full_attn'])} {len(ops['sparse_attn'])}"
        )
    memcpy = {i: label for i, _, label in c.execute("select * from ENUM_CUDA_MEMCPY_OPER")}
    transfers = defaultdict(list)
    volume = Counter()
    readbacks = []
    transfers_t = []
    for table in ["MEMCPY", "MEMSET"]:
        for row in c.execute(
            f"select * from CUPTI_ACTIVITY_KIND_{table} where end>? and start<?", (begin, finish)
        ):
            a, b = max(begin, row["start"]), min(finish, row["end"])
            name = memcpy[row["copyKind"]] if table == "MEMCPY" else "memset"
            transfers[name].append(b - a)
            volume[name] += row["bytes"]
            transfers_t.append((a, b))
            if name == "Device-to-Host":
                key = (row["globalPid"], row["correlationId"])
                ca, cb = api_by_key.get(key, (0, 0))
                tag = tags.get(key, {})
                readbacks.append(
                    dict(
                        start_s=(a - begin) / 1e9,
                        bytes=row["bytes"],
                        copy_us=(b - a) / 1e3,
                        api_ms=(cb - ca) / 1e6,
                        block=tag.get("block", ""),
                        cache=tag.get("cache", ""),
                    )
                )
    all_busy = merged(intervals + transfers_t)
    gaps = [
        (a, b)
        for (_, a), (b, _) in zip([(begin, begin)] + all_busy, all_busy + [(finish, finish)])
        if b > a
    ]
    gaps.sort(key=lambda ab: ab[0] - ab[1])
    stalls = []
    for a, b in gaps[:20]:
        overlap, name = max(
            [(min(y, b) - max(x, a), n) for x, y, n in cpu if y > a and x < b] + [(0, "")]
        )
        active = [text for rs in ranges.values() for x, y, text in rs if x <= a and y >= b]
        stalls.append(
            dict(
                start_s=(a - begin) / 1e9,
                duration_ms=(b - a) / 1e6,
                overlap_api=name,
                overlap_ms=overlap / 1e6,
                nvtx=" ".join(active),
            )
        )
    ranked = []
    for (op, kid, name, shape, (regs, smem, carve)), dur in sorted(
        by_kernel.items(), key=lambda kv: -sum(kv[1])
    ):
        grid = shape[0] * shape[1] * shape[2]
        size = shape[3] * shape[4] * shape[5]
        # Use the observed SM carve-out, also report the hardware upper bound.
        occ = calc(size, regs, smem, grid)
        if carve:
            occ["carveout_occupancy_pct"] = calc(size, regs, smem, grid, carve)[
                "theoretical_occupancy_pct"
            ]
        else:
            occ["carveout_occupancy_pct"] = None
        ranked.append(
            dict(
                op=op,
                name=name,
                **distribution(dur),
                wall_pct=100 * sum(dur) / (finish - begin),
                grid="x".join(map(str, shape[:3])),
                block="x".join(map(str, shape[3:])),
                regs=regs,
                shared_bytes=smem,
                carveout_bytes=carve,
                **occ,
                demangled=names[kid],
            )
        )

    def sorted_summary(rows):
        return {
            k: distribution(v) for k, v in sorted(rows.items(), key=lambda kv: -sum(kv[1])) if v
        }

    op_summary = sorted_summary(ops)

    def item(k, v):
        return dict(
            operation=k,
            **v,
            wall_pct=v["total_s"] * 100 / wall,
            kernel_pct=v["total_s"] * 1e11 / total,
        )

    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "gaps.csv", stalls)
    if readbacks:
        write_csv(out / "d2h.csv", readbacks)
    write_csv(out / "operations.csv", [item(k, v) for k, v in op_summary.items()])
    write_csv(out / "kernels.csv", ranked)
    write_csv(
        out / "steps.csv",
        [
            dict(step=s, mode=m, kernels=len(ds), gpu_s=sum(ds) / 1e9, mean_block_ms=sum(ds) / 50e6)
            for (s, m), ds in sorted(by_step.items())
        ],
    )
    # Densities (ms of work in each 100 ms bin). No CPU range timing is used here.
    bins = [Counter() for _ in range((finish - begin + 99999999) // 100000000)]
    for a, b, op, name in details:
        for i in range((a - begin) // 100000000, (b - 1 - begin) // 100000000 + 1):
            edge = begin + i * 100000000
            bins[i][op] += (min(b, edge + 100000000) - max(a, edge)) / 1e6
    write_csv(
        out / "timeline.csv",
        [
            dict(start_s=i / 10, **{k: round(bin_[k], 5) for k in op_summary})
            for i, bin_ in enumerate(bins)
        ],
    )
    summary = dict(
        profile=meta["profile"],
        case=meta["case_id"],
        seed=meta["seed"],
        gpu=gpu["name"],
        warm_case=meta.get("warm_case_id", meta["case_id"]),
        warmup_s=meta["runs"][0]["wall_s"],
        wall_s=wall,
        active_s=seconds(all_busy),
        kernel_union_s=seconds(intervals),
        kernel_s=total / 1e9,
        launches=len(intervals),
        idle_s=wall - seconds(all_busy),
        largest_gaps_s=[[(a - begin) / 1e9, (b - a) / 1e9] for a, b in gaps[:10]],
        nvtx_stage_host_s=stage_wall,
        gpu_stages=sorted_summary(stages),
        blocks={
            m: dict(blocks=n, total_s=sum(by_mode[m]) / 1e9, block_ms=sum(by_mode[m]) / n / 1e6)
            for m, n in blocks.items()
        },
        operations=op_summary,
        api=sorted_summary(api),
        transfers={k: dict(bytes=volume[k], **distribution(v)) for k, v in transfers.items()},
        telemetry=run["telemetry"]["trtllm"],
        media=run["media"],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "wall / busy / kernels / gaps",
        wall,
        summary["active_s"],
        summary["kernel_s"],
        summary["idle_s"],
    )
    print("blocks", summary["blocks"])
    print("ops", [(k, round(v["total_s"], 3)) for k, v in op_summary.items()])
    print("gaps", summary["largest_gaps_s"][:4])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--ncu-root", type=Path, default=Path("/opt/nvidia/nsight-compute/2025.3.1")
    )
    args = parser.parse_args()
    analyze(args.db, args.out, args.ncu_root)
