import pytest
import torch
from uavrec.paths import load_config
from uavrec.wind.train import train


def test_resume_reproduces_uninterrupted_training(tmp_path):
    torch.set_num_threads(2)
    cfg = load_config("config/smoke.json", {"train": {"epochs": 2}})
    full, partial = tmp_path/"full", tmp_path/"partial"
    train(cfg, "static", full, "cpu", log=lambda _: None)
    class Interrupted(Exception):
        pass
    def interrupt_at_second_epoch(message):
        if message.startswith("epoch=2 "):
            raise Interrupted()
    with pytest.raises(Interrupted):
        train(cfg, "static", partial, "cpu", log=interrupt_at_second_epoch)
    interrupted = torch.load(partial/"last.pt", weights_only=False)
    assert interrupted["epoch"] == 1
    train(cfg, "static", partial, "cpu", log=lambda _: None, resume=partial/"last.pt")
    expected, actual = [torch.load(d/"last.pt", weights_only=False) for d in (full, partial)]
    assert actual["epoch"] == 2
    for key, value in expected["state_dict"].items():
        torch.testing.assert_close(actual["state_dict"][key], value, rtol=0, atol=0)
