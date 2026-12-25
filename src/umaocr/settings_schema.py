"""Configuration boundary schemas; runtime consumers still receive plain dicts."""

from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .core import GAME_PROCESSES, MIN_FONT_PX

Number = Annotated[int | float, Field(allow_inf_nan=False)]
APP_TIMING_ERROR = "捕获频率、稳定时间、置信度或请求超时配置无效"


class SettingsSchema(BaseModel):
    # Preserve custom backend/model options without coercing strings or booleans.
    model_config = ConfigDict(strict=True, extra="allow", hide_input_in_errors=True)
    error_message: ClassVar[str] = "配置格式无效"
    messages: ClassVar[dict[str, str]] = {}

    @classmethod
    def read(cls, value):
        try:
            return cls.model_validate(value).model_dump()
        except ValidationError as error:
            first = error.errors(include_input=False, include_url=False)[0]
            cause = first.get("ctx", {}).get("error")
            message = str(cause) if isinstance(cause, ValueError) else cls.messages.get(
                first["loc"][0] if first["loc"] else "", cls.error_message
            )
            # Do not expose Pydantic's diagnostic input/context to UI or logs.
            raise ValueError(message) from None


class ApiAdvanced(SettingsSchema):
    model_config = ConfigDict(strict=True, extra="ignore", hide_input_in_errors=True)
    error_message = "API 高级选项格式无效"
    messages = {
        "concurrency": "API 并发数须为 1 至 16 的整数",
        "request_interval_seconds": "API 请求间隔须在 0 至 60 秒之间",
        "batch_enabled": "小批量翻译开关须为布尔值",
    }
    concurrency: int = Field(default=1, ge=1, le=16)
    request_interval_seconds: float = Field(default=0.0, ge=0, le=60, allow_inf_nan=False)
    batch_enabled: bool = True


class TranslationSettings(SettingsSchema):
    messages = {
        "backend": "翻译后端须为 local 或 api",
        "device": "翻译设备须为 auto、GPU 或 CPU",
        "model_profiles": "翻译模型档案须为 hy 或 generic",
        "model": "翻译模型名称须为非空单行文本",
        "mode": "翻译模式须为 umamusume 或 general",
    }
    backend: Literal["local", "api"]
    device: Literal["auto", "GPU", "CPU"]
    model_profiles: dict[str, Literal["hy", "generic"]]
    model: str
    mode: Literal["umamusume", "general"]
    download_source: str
    gpu_uuid: str = ""
    local_context_k: int = Field(default=16, ge=1, le=128)
    local_concurrency: int = Field(default=8, ge=1, le=16)

    @model_validator(mode="after")
    def validate_capacity(self):
        if self.local_context_k < self.local_concurrency:
            raise ValueError("本地模型每路至少需要 1K 上下文")
        return self

    @field_validator("gpu_uuid")
    @classmethod
    def gpu_identifier(cls, value):
        import re

        if value and not re.fullmatch(r"GPU-[A-Za-z0-9-]+", value):
            raise ValueError("翻译显卡标识无效，请重新检测显卡")
        return value

    @field_validator("model")
    @classmethod
    def model_name(cls, value):
        if not value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError(cls.messages["model"])
        return value

    @field_validator("download_source", mode="before")
    @classmethod
    def migrate_source(cls, value):
        return value if value in ("modelscope", "hf-mirror", "hf-mirror-net", "huggingface") else "modelscope"


class OCRSettings(SettingsSchema):
    model_config = ConfigDict(extra="ignore")
    cpu_threads: int = Field(default=4, gt=0)
    onnx: dict = Field(default_factory=dict)


class AppSettings(SettingsSchema):
    error_message = APP_TIMING_ERROR
    model_config = ConfigDict(extra="ignore")
    capture_hz: Number = Field(default=16, gt=0, le=30)
    stable_ms: Number = Field(default=150, ge=0)
    max_wait_ms: Number = 800
    confidence: Number = Field(default=0.65, ge=0, le=1)
    request_timeout_seconds: Number = Field(default=15, gt=0)

    @model_validator(mode="after")
    def stable_before_timeout(self):
        if self.stable_ms > self.max_wait_ms:
            raise ValueError(APP_TIMING_ERROR)
        return self


class UISettings(SettingsSchema):
    disabled_hotkeys: list[str] = Field(default_factory=lambda: ["select"])
    hotkeys: dict[str, str] = Field(default_factory=dict)
    messages = {
        "display_mode": "字幕模式须为 original 或 fixed",
        "overlay_geometry": "字幕位置配置须为四个整数",
    }
    font_px: int = 14
    original_font_px: int = 22
    opacity: int = 82
    locked: bool = False
    overlay_geometry: list[int] = Field(default_factory=lambda: [100, 700, 600, 220], min_length=4, max_length=4)
    display_mode: Literal["original", "fixed"] = "original"
    original_opacity: int = 82
    original_style: Literal["native", "simple", "glass", "classic"] = "native"

    @field_validator("font_px", "original_font_px", "opacity", "original_opacity", mode="before")
    @classmethod
    def clamp_display(cls, value, info):
        minimum, maximum = (MIN_FONT_PX, 48) if info.field_name in ("font_px", "original_font_px") else (20, 100)
        try:
            return max(minimum, min(maximum, int(value)))
        except (ValueError, TypeError, OverflowError):
            raise ValueError("字幕字号或透明度配置无效") from None


class BindingSettings(SettingsSchema):
    error_message = "游戏窗口绑定配置无效"
    enabled: bool = True
    process_name: str = GAME_PROCESSES[0]
    relative_roi: list[Number] | None = None
    divider_ratio: Annotated[float, Field(gt=0, lt=1)] | None = None
    screen_divider_ratio: Annotated[float, Field(gt=0, lt=1)] | None = None

    @field_validator("process_name")
    @classmethod
    def known_process(cls, value):
        if value.casefold() not in {name.casefold() for name in GAME_PROCESSES}:
            raise ValueError(cls.error_message)
        return value

    @field_validator("relative_roi", mode="before")
    @classmethod
    def relative_region(cls, value):
        if value is None:
            return None
        from .tracking import validate_relative

        return list(validate_relative(value))
