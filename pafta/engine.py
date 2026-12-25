"""Derin öğrenme modellerini ekran kartında ya da işlemcide çalıştırma."""
import os
import time

import numpy as np

FAST = ("DmlExecutionProvider", "CUDAExecutionProvider")
wanted = os.environ.get("PAFTA_GPU", "1") != "0"
note = ""                     # son açılan modelin nerede çalıştığı


def available():
    """Kurulu hızlandırıcı (DirectML: NVIDIA, AMD ve Intel kartları)"""
    import onnxruntime as ort
    return next((p for p in FAST if p in ort.get_available_providers()), None)


def _session(model, provider):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if provider == "DmlExecutionProvider":            # DirectML bu ikisini ister
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model, opts, providers=[provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else [provider])


def _alike(a, b):
    """Kart sonucu işlemciyle aynı mı? Yarım duyarlıklı hesap için küçük fark hoş görülür."""
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            return False
        if x.size and x.dtype.kind == "f":
            wide = max(float(np.abs(y).max()), 1e-6)
            if not np.isfinite(x).all() or float(np.abs(x - y).mean()) > .01 * wide:
                return False
    return True


class Net:
    """ONNX oturumu. İlk parçada kart ile işlemcinin sonucu karşılaştırılır; tutmazsa ya da kart hata verirse işlemciyle sürer."""

    def __init__(self, model):
        self.model, self.fast = model, None
        self.net = _session(model, "CPUExecutionProvider")
        kind = available() if wanted else None
        if kind:
            try:
                fast = _session(model, kind)
                self.fast = fast if kind in fast.get_providers() else None
            except Exception:                         # kart yok ya da modeli desteklemiyor
                self.fast = None
        self.sure = False
        self._tell("ekran kartı" if self.fast else "işlemci")
        self.get_inputs, self.get_outputs, self.get_modelmeta = self.net.get_inputs, self.net.get_outputs, self.net.get_modelmeta

    @staticmethod
    def _tell(text):
        global note
        note = text

    def run(self, names, feed):
        if self.fast is None:
            return self.net.run(names, feed)
        try:
            got = self.fast.run(names, feed)
        except Exception:
            self.fast = None
            self._tell("işlemci (ekran kartı bu modelde hata verdi)")
            return self.net.run(names, feed)
        if not self.sure:
            right = self.net.run(names, feed)
            if not _alike(got, right):
                self.fast = None
                self._tell("işlemci (ekran kartının sonucu tutmadı)")
                return right
            self.sure = True
        return got


def _probe():
    """Hız denemesi için küçük evrişim ağı"""
    from onnx import TensorProto, helper, numpy_helper
    r = np.random.default_rng(0)
    nodes, weights, last = [], [], "x"
    for i, (a, b) in enumerate([(3, 64), *[(64, 64)] * 10]):
        weights.append(numpy_helper.from_array((r.normal(0, 1, (b, a, 3, 3)) / np.sqrt(9 * a)).astype("float32"), f"w{i}"))
        nodes += [helper.make_node("Conv", [last, f"w{i}"], [f"c{i}"], pads=[1, 1, 1, 1]), helper.make_node("Relu", [f"c{i}"], [f"r{i}"])]
        last = f"r{i}"
    shape = lambda n, c: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, 512, 512])
    m = helper.make_model(helper.make_graph(nodes, "hiz", [shape("x", 3)], [shape(last, 64)], weights), opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return m.SerializeToString()


def measure():
    """İşlemci ve kartın aynı işi bitirme süresi (saniye) -> (işlemci, kart ya da None, açıklama)"""
    model, x = _probe(), {"x": np.random.default_rng(1).normal(0, 1, (1, 3, 512, 512)).astype("float32")}

    def clock(net):
        net.run(None, x)
        t = time.perf_counter()
        out = [net.run(None, x) for _ in range(3)][-1]
        return (time.perf_counter() - t) / 3, out
    cpu, right = clock(_session(model, "CPUExecutionProvider"))
    kind = available()
    if not kind:
        return cpu, None, "Bu kurulumda ekran kartı desteği yok."
    try:
        net = _session(model, kind)
        if kind not in net.get_providers():
            return cpu, None, "Uygun ekran kartı bulunamadı."
        gpu, got = clock(net)
    except Exception:
        return cpu, None, "Uygun ekran kartı bulunamadı ya da sürücüsü eski."
    if not _alike(got, right):
        return cpu, None, "Ekran kartının sonucu işlemciyle tutmadı; kullanılmayacak."
    return cpu, gpu, ""
