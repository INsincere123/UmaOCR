"""Local model profiles; never download as part of inference."""

BACKEND_VERSION = "llama.cpp-b11609-chat-v1"
DEFAULT_MODEL = "hy-mt2:1.8b-q8_0"
LEGACY_MODEL = "translategemma:4b"
HY_STYLE = (
    "《赛马娘》本地化：对白与称呼自然，说明简洁；保留原意、语气、数字、条件、否定和程度，不增写。"
)
PROMPT_TASK_VERSION = "task-prompts-v2"

# Bump when the bounded source-derived constraints change; automatic cache isolation
# must follow prompt semantics, including sentences with no dictionary dependency.
HY_CONSTRAINT_VERSION = "source-constraints-v1"

HY_PREFIX = "日文译成简体中文，仅输出译文：\n"
HY_STRUCTURED_PREFIX = "日文译成简体中文：\n"


def is_hy(model, profile="auto"):
    return profile == "hy" if profile != "auto" else model.startswith(("hy-mt2:", "hy-mt2-"))


def effective_settings(settings):
    if settings.get("backend", "local") != "api":
        return settings
    from .api_translation import DEFAULT_API

    model = settings.get("api", DEFAULT_API)["model"]
    return {**settings, "model": model, "model_profiles": {}, "model_presets": {}}


def profile_for(settings, model=None):
    model = model or settings["model"]
    preset = settings.get("model_presets", {}).get(model)
    if preset:
        return preset["profile"]
    if model == DEFAULT_MODEL:
        return "hy"
    return settings.get("model_profiles", {}).get(model, "hy" if is_hy(model) else "generic")


def options(settings):
    result = {key: settings[key] for key in ("num_ctx", "num_predict", "temperature")}
    if is_hy(settings["model"], profile_for(settings)):
        result.update(temperature=0.7, top_p=0.6, top_k=20, repeat_penalty=1.05)
    preset = settings.get("model_presets", {}).get(settings["model"])
    if preset:
        result.update(preset["parameters"])
    return result
