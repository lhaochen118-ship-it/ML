import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.batchsize import fit_with_batch_fallback, DEFAULT_LADDER

class FakeOOM(RuntimeError):
    pass

def test_falls_back_to_largest_fitting():
    def train(bs):
        if bs > 300: raise FakeOOM("CUDA out of memory. Tried to allocate")
        return bs * 2
    res, bs, tried = fit_with_batch_fallback(train, log=lambda *_: None)
    assert bs == 300 and res == 600 and [t for t, o in tried if o == "oom"] == [512, 500, 450, 400, 350]

def test_mid_training_oom_also_falls_back():
    calls = []
    def probe(bs): calls.append(bs)
    def train(bs):
        if bs >= 450: raise RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
        return "done"
    _, bs, _ = fit_with_batch_fallback(train, probe_fn=probe, log=lambda *_: None)
    assert bs == 400 and calls[:3] == [512, 500, 450]

def test_non_oom_error_is_raised():
    def train(bs): raise ValueError("bug")
    try:
        fit_with_batch_fallback(train); assert False
    except ValueError:
        pass

def test_cap_by_n_train():
    _, bs, _ = fit_with_batch_fallback(lambda b: b, n_train=120, log=lambda *_: None)
    assert bs == 100
    _, bs, _ = fit_with_batch_fallback(lambda b: b, n_train=5, log=lambda *_: None)
    assert bs == 5

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f()
    print("batchsize tests passed; ladder", DEFAULT_LADDER)
