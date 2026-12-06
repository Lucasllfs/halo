"""Measurement session against vLLM serving Inkling 2 Mini, run inside the vLLM container on any host (Modal or
Hugging Face Jobs). For each server spec it starts ``vllm serve`` on localhost, waits until healthy, runs the spec's
phases and stops it: smoke (plain chat, tool call, trigger), generation throughput at fixed concurrency on real
requests, sequential TTFT per system prompt, and prompt log-probs of fixed token ids. No network time enters the
numbers.

    python vllm_session.py --spec spec.json --out-dir /outputs/spike/<tag> [--set KEY=VALUE ...]

``--set`` substitutes ``{KEY}`` in the spec's strings (model and file paths differ per host).
"""

import argparse
import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path

PORT = 8000
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompt"


def vllm_command(model: str, served_name: str, *, prefix_caching: bool = True, dspark: bool = False,
                 max_model_len: int = 65536, extra: list[str] | None = None) -> list[str]:
    """The ``vllm serve`` line every number of the project comes from (sampling and eval use the same flags)."""
    cmd = [
        "vllm", "serve", model, "--served-model-name", served_name, "--host", "0.0.0.0", "--port", str(PORT),
        "--reasoning-parser", "inkling", "--tool-call-parser", "inkling", "--enable-auto-tool-choice",
        "--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.92", "--seed", "0",
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
    ]
    if dspark:
        cmd += ["--speculative-config",
                json.dumps({"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"})]
    return cmd + list(extra or [])


def wait_healthy(proc, timeout_s: float = 1800) -> float:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with {proc.returncode} before becoming healthy")
        try:
            if httpx.get(f"http://localhost:{PORT}/health", timeout=5).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        time.sleep(3)
    raise TimeoutError("vllm did not become healthy")


async def _chat(client, body: dict, stream: bool = False) -> dict:
    """One chat completion; with ``stream`` also the time to the first streamed token (reasoning or content)."""
    t0 = time.perf_counter()
    if not stream:
        r = await client.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        return {"data": r.json(), "latency_s": time.perf_counter() - t0}
    first = None
    async with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True,
                                                                     "stream_options": {"include_usage": True}}) as r:
        r.raise_for_status()
        usage = None
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                first = time.perf_counter() - t0
    return {"ttft_s": first, "latency_s": time.perf_counter() - t0, "usage": usage}


async def _phase_smoke(client, phase: dict) -> dict:
    """A plain chat turn and a turn that should call a tool, at the given effort."""
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    out = {}
    for name, body in {
        "chat": {"messages": [{"role": "user", "content": "In two sentences, what is a mixture-of-experts model?"}]},
        "tool_call": {"messages": [{"role": "user", "content": "What's the weather in Lisbon right now?"}],
                      "tools": tools},
        "ui_trigger": {"messages": [{"role": "system", "content": (PROMPT_DIR / "trigger.txt").read_text().strip()},
                                    {"role": "user", "content": "Compare Python, Go and Rust for a CLI tool."}]},
    }.items():
        body = {"model": phase["served_name"], "max_tokens": 2048, "temperature": 0.0, "seed": 0,
                "reasoning_effort": phase.get("effort", "low"),
                "chat_template_kwargs": {"reasoning_effort": phase.get("effort", "low")}, **body}
        res = await _chat(client, body)
        msg = res["data"]["choices"][0]["message"]
        out[name] = {"content": msg.get("content"), "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                     "tool_calls": msg.get("tool_calls"), "finish_reason": res["data"]["choices"][0]["finish_reason"],
                     "usage": res["data"].get("usage"), "latency_s": round(res["latency_s"], 2)}
    return out


async def _phase_throughput(client, phase: dict) -> dict:
    """Generation throughput at fixed concurrency on real requests: the S3 sampling setup (system prompt file,
    scenario chats, effort, max_tokens)."""
    reqs = [json.loads(l) for l in Path(phase["requests"]).read_text().splitlines() if l.strip()][: phase["n"]]
    system = Path(phase["system"]).read_text().strip() if phase.get("system") else None
    sem = asyncio.Semaphore(phase["concurrency"])
    results, errors = [], []

    async def one(i, req):
        msgs = ([{"role": "system", "content": system}] if system else []) + req["messages"]
        body = {"model": phase["served_name"], "messages": msgs, "max_tokens": phase.get("max_tokens", 4096),
                "temperature": 0.8, "top_p": 0.95, "seed": i, "reasoning_effort": phase.get("effort", "low"),
                "chat_template_kwargs": {"reasoning_effort": phase.get("effort", "low")}}
        if req.get("tools"):
            body["tools"] = req["tools"]
        async with sem:
            try:
                results.append(await _chat(client, body, stream=True))
            except Exception as exc:  # counted, so one bad request does not hide the throughput of the rest
                errors.append(f"{req.get('id')}: {type(exc).__name__}: {str(exc)[:300]}")

    t0 = time.perf_counter()
    await asyncio.gather(*(one(i, r) for i, r in enumerate(reqs)))
    wall = time.perf_counter() - t0
    usages = [r["usage"] for r in results if r.get("usage")]
    out_tok = sum(u["completion_tokens"] for u in usages)
    in_tok = sum(u["prompt_tokens"] for u in usages)
    ttfts = sorted(r["ttft_s"] for r in results if r.get("ttft_s") is not None)
    return {"requests": len(results), "concurrency": phase["concurrency"], "wall_s": round(wall, 1),
            "prompt_tokens": in_tok, "completion_tokens": out_tok,
            "output_tok_per_s": round(out_tok / wall, 1), "requests_per_hour": round(len(results) / wall * 3600),
            "ttft_median_s": round(ttfts[len(ttfts) // 2], 3) if ttfts else None,
            "errors": len(errors), "error_samples": errors[:5]}


async def _phase_ttft(client, phase: dict) -> dict:
    """Sequential (concurrency 1) time to first token for each system-prompt variant over the same user requests.
    The first request of each variant is reported apart: with prefix caching it is the one that fills the cache."""
    reqs = [json.loads(l) for l in Path(phase["requests"]).read_text().splitlines() if l.strip()][: phase["n"]]
    out = {}
    for label, system_file in phase["systems"].items():
        system = Path(system_file).read_text().strip() if system_file else None
        rows = []
        for i, req in enumerate(reqs):
            msgs = ([{"role": "system", "content": system}] if system else []) + req["messages"]
            body = {"model": phase["served_name"], "messages": msgs, "max_tokens": 8, "temperature": 0.0,
                    "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}
            if req.get("tools"):
                body["tools"] = req["tools"]
            res = await _chat(client, body, stream=True)
            rows.append({"ttft_s": res["ttft_s"], "prompt_tokens": (res["usage"] or {}).get("prompt_tokens")})
        rest = sorted(r["ttft_s"] for r in rows[1:])
        out[label] = {"first_ttft_s": round(rows[0]["ttft_s"], 4), "median_ttft_s": round(rest[len(rest) // 2], 4),
                      "p90_ttft_s": round(rest[int(len(rest) * 0.9)], 4), "n": len(rows),
                      "median_prompt_tokens": sorted(r["prompt_tokens"] for r in rows)[len(rows) // 2]}
    return out


async def _phase_logprobs(client, phase: dict) -> dict:
    """Prompt log-probs of fixed token-id sequences (/v1/completions with prompt_logprobs), written to a JSON file."""
    items = json.loads(Path(phase["prompts"]).read_text())
    out = []
    for item in items:
        r = await client.post("/v1/completions", json={"model": phase["served_name"], "prompt": item["input_ids"],
                                                       "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0})
        r.raise_for_status()
        plp = r.json()["choices"][0]["prompt_logprobs"]
        ids = item["input_ids"]
        out.append([None if d is None else d[str(ids[i])]["logprob"] for i, d in enumerate(plp)])
    Path(phase["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(phase["out"]).write_text(json.dumps(out))
    return {"prompts": len(out), "out": phase["out"]}


PHASES = {"smoke": _phase_smoke, "throughput": _phase_throughput, "ttft": _phase_ttft, "logprobs": _phase_logprobs}


def tee_output(stream, log) -> None:
    """Copies the server's output to its log and to this process's stdout, the only live view a batch job has."""
    for line in stream:
        log.write(line)
        log.flush()
        print(f"[vllm] {line}", end="", flush=True)


def run_session(servers: list[dict], out_dir: Path, image: str = "") -> dict:
    """Runs every server spec in order; the vLLM log and the results land in ``out_dir``."""
    import httpx

    results = {"image": image, "servers": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, spec in enumerate(servers):
        cmd = vllm_command(spec["model"], spec["served_name"], prefix_caching=spec.get("prefix_caching", True),
                           dspark=spec.get("dspark", False), extra=spec.get("extra"))
        log_path = out_dir / f"vllm_{k}_{spec['served_name']}.log"
        record = {"label": spec.get("label", spec["served_name"]), "cmd": cmd, "log": str(log_path), "phases": {}}
        with open(log_path, "w") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            tee = threading.Thread(target=tee_output, args=(proc.stdout, log), daemon=True)
            tee.start()
            try:
                record["startup_s"] = round(wait_healthy(proc), 1)

                async def run_phases():
                    async with httpx.AsyncClient(base_url=f"http://localhost:{PORT}", timeout=1800) as client:
                        for phase in spec["phases"]:
                            phase = {"served_name": spec["served_name"], **phase}
                            t0 = time.time()
                            try:
                                res = await PHASES[phase["kind"]](client, phase)
                            except Exception as exc:  # recorded; the next phase still runs
                                res = {"error": f"{type(exc).__name__}: {exc}"}
                            res["phase_wall_s"] = round(time.time() - t0, 1)
                            record["phases"][phase.get("label", phase["kind"])] = res
                            print(json.dumps({phase.get("label", phase["kind"]): res})[:3000], flush=True)

                asyncio.run(run_phases())
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                tee.join(timeout=30)
        results["servers"].append(record)
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results


def substitute(obj, values: dict[str, str]):
    if isinstance(obj, str):
        for k, v in values.items():
            obj = obj.replace("{" + k + "}", v)
        return obj
    if isinstance(obj, list):
        return [substitute(x, values) for x in obj]
    if isinstance(obj, dict):
        return {k: substitute(v, values) for k, v in obj.items()}
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image", default="")
    ap.add_argument("--set", action="append", default=[], help="KEY=VALUE substituted for {KEY} in the spec")
    args = ap.parse_args()
    values = dict(s.split("=", 1) for s in args.set)
    servers = substitute(json.loads(Path(args.spec).read_text()), values)
    res = run_session(servers, Path(args.out_dir), args.image)
    print(json.dumps(res, indent=1)[:8000])


if __name__ == "__main__":
    main()
