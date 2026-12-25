"""Pinned official translation weights; inference never downloads files."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BuiltinModel:
    id: str
    label: str
    filename: str
    size: int
    sha256: str
    repo: str
    revision: str
    ms_revision: str
    description: str

    @property
    def path(self):
        return ".downloads/hy-mt2/" + self.filename

    def url(self, source):
        if source == "modelscope":
            return f"https://modelscope.cn/models/Tencent-Hunyuan/{self.repo}/resolve/{self.ms_revision}/{self.filename}"
        host = {"huggingface": "huggingface.co", "hf-mirror": "hf-mirror.com", "hf-mirror-net": "hf-mirror.net"}[source]
        return f"https://{host}/tencent/{self.repo}/resolve/{self.revision}/{self.filename}"


BUILTINS = {}
for size, revision, ms_revision, entries in (
    ("1.8B", "a0c709d9fac510f2c807aa3af52872340dc37a4a", "ef1d40b8b315575d30d1eb6579996130b8fc0bb2", (
        ("Q4_K_M", 1133080448, "dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699"),
        ("Q6_K", 1474785120, "d98fe604dec1f28f58f80d7d560f7177e584d3b8e5835862687660e5ff97cb40"),
        ("Q8_0", 1908528192, "5c3fe0b1408a5ceb0143184ef247b11b579c525f4b02b060e6c851bb76fef1a4"))),
    ("7B", "ab8472660ac61fac25f1af43fac2599d52a8a775", "0ea6c87047cb05b5bc10cd51ee484e2ed0f6cb5f", (
        ("Q4_K_M", 4624648896, "9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b"),
        ("Q6_K", 6164482720, "88ef0aba59952a4cfe4be36cb5baf797dbb370bc60e9dcbd7297036021e52831"),
        ("Q8_0", 7981928896, "58b3ad55dd6f6fa08c695cddc34fb5f8f708a844f78ae10508071914b0ed67c0"))),
):
    for quant, length, digest in entries:
        prefix = "HY" if size == "7B" and quant != "Q4_K_M" else "Hy"
        grade = {"Q4_K_M": "轻量", "Q6_K": "标准", "Q8_0": "精细"}[quant]
        description = {"Q4_K_M": "占用较低，适合低显存电脑。", "Q6_K": "兼顾精度与占用，适合日常翻译。", "Q8_0": "量化损失更小，占用略高。"}[quant]
        if size == "7B":
            description = "更大的模型，可用于复杂文本；占用更高，响应可能更慢。"
        item = BuiltinModel(f"hy-mt2:{size.lower()}-{quant.lower()}",
                            f"{'进阶' if size == '7B' else ''}{grade} · {size} {quant}",
                            f"{prefix}-MT2-{size}-{quant}.gguf", length, digest,
                            f"Hy-MT2-{size}-GGUF", revision, ms_revision, description)
        BUILTINS[item.id] = item


def recommended_model(memory_mib=0):
    quant = "q4_k_m" if memory_mib <= 4096 else "q6_k" if memory_mib <= 8192 else "q8_0"
    return "hy-mt2:1.8b-" + quant
