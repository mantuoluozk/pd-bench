import json
from pathlib import Path

import pytest

from pd_bench.config import WorkloadConfig, list_scenarios, load_config
from pd_bench.payloads import PayloadBuilder


def test_load_minimal_and_suite_configs():
    root = Path(__file__).resolve().parent.parent
    q = load_config(root / "configs/quickstart.yaml")
    assert q.workload.api == "chat"
    assert q.workload.p_cache_hit == 0.90
    assert q.workload.d_feed_cache_hit == 0.99
    assert q.sla.ttft_ms == {"mean": 4000.0}
    assert q.sla.tpot_ms == {"mean": 20.0}

    scenarios = list_scenarios(root / "configs/suite_example.yaml")
    assert len(scenarios) == 7
    with pytest.raises(ValueError, match="pass -s"):
        load_config(root / "configs/suite_example.yaml")

    sc_nc = load_config(root / "configs/suite_example.yaml", scenario="agent_40k_200_nocache")
    assert sc_nc.workload.p_cache_hit == 0.0
    assert sc_nc.workload.d_feed_cache_hit == 0.99
    assert sc_nc.sla.ttft_ms == {"p90": 8000.0}
    assert sc_nc.sla.tpot_ms == {}

    sc_single = load_config(root / "configs/suite_example.yaml", scenario="short_200_200_single")
    assert sc_single.mode == "single"


def test_rejects_generate_and_missing_tokenizer(tmp_path):
    f1 = tmp_path / "gen.yaml"
    f1.write_text(
        "endpoints:\n  router: http://127.0.0.1:30000\napi: generate\ntokenizer_path: /tmp/m\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chat"):
        load_config(f1)

    f2 = tmp_path / "notok.yaml"
    f2.write_text(
        "endpoints:\n  router: http://127.0.0.1:30000\nscenarios:\n  - name: s\n    input_len: 100\n    output_len: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tokenizer_path is required"):
        load_config(f2)


def test_invalid_sla_key(tmp_path):
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        "endpoints:\n  router: http://127.0.0.1:30000\nallow_fake_prompt: true\nsla:\n  ttft_p42: 1000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown SLA metric"):
        load_config(cfg_file)


def test_chat_payload_natural_prose_and_dataset(tmp_path):
    wl = WorkloadConfig(input_len=1024, output_len=64, page_size=256, p_cache_hit=0.90, allow_fake_prompt=True)
    pb_p = PayloadBuilder(wl, role="p")
    assert pb_p.prefix_len == 768
    assert pb_p.output_len == 1
    p0 = pb_p.build(0, model_id="m")
    p1 = pb_p.build(1, model_id="m")
    assert p0["model"] == "m"
    assert p0["max_tokens"] == 1
    assert p0["stream"] is True
    c0, c1 = p0["messages"][0]["content"], p1["messages"][0]["content"]
    assert c0[:500] == c1[:500]
    assert c0 != c1

    wl_nc = WorkloadConfig(input_len=256, output_len=16, p_cache_hit=0.0, allow_fake_prompt=True)
    pb_nc = PayloadBuilder(wl_nc, role="p")
    assert pb_nc.build(0)["messages"][0]["content"][:20] != pb_nc.build(1)["messages"][0]["content"][:20]

    ds = tmp_path / "ds.jsonl"
    ds.write_text(json.dumps({"prompt": "hi", "input_len": 2, "output_len": 12}) + "\n", encoding="utf-8")
    pb_ds = PayloadBuilder(WorkloadConfig(dataset_path=str(ds), output_len=16), role="d")
    assert pb_ds.build(0)["max_tokens"] == 12
    assert pb_ds.expected_lengths(0) == (2, 12)
