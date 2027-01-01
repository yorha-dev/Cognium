import os
from typing import override

from config import MODELS_PATH
from stable_diffusion_cpp import StableDiffusion

from providers.ai_provider import AIProvider


class SDCppProvider(AIProvider):
    _instance = None
    _suports = ["image"]
    model_type = "image"

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def name(self) -> str:
        return "sdcpp"

    @override
    def _load(self, **config) -> None:
        temp_path = os.path.join(MODELS_PATH, "Image", self._model_name)

        if not os.path.isdir(temp_path):
            raise FileNotFoundError(f"Image model directory not found: {temp_path}")

        files = sorted(
            file
            for file in os.listdir(temp_path)
            if file.lower().rsplit(".", 1)[-1] in ("gguf", "safetensors", "pt")
        )

        if not files:
            raise FileNotFoundError(f"No usable image model found in {temp_path}")

        self._model_path = os.path.join(temp_path, files[0])

        self._model = StableDiffusion(
            model_path=self._model_path,
            llm_path="",  # For future implementation
            llm_vision_path="",  # For future implementation
            t5xxl_path="",  # For future implementation
            taesd_path="",  # For future implementation
            vae_path="",  # For future implementation
            lora_model_dir="",  # For future implementation
            wtype="default",
            verbose=False,
        )

    def _generation_status(self, step: int, steps: int, time: float) -> None:
        print(f"\033[92m[IMAGE GEN]\033[0m step {step} of {steps}")

    @override
    def generate(self, model_name: str, **config) -> list:
        self.load_model(model_name, **config)
        cancel_event = config.get("cancel_event")

        def progress_callback(step: int, steps: int, elapsed: float) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Image generation cancelled")

            self._generation_status(step, steps, elapsed)

        with self._get_model_lock():
            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            output = model.generate_image(
                progress_callback=progress_callback,
                preview_interval=2,
                prompt=config.get("prompt"),
                negative_prompt=config.get("negative_prompt", ""),
                clip_skip=config.get("clip_skip", -1),
                init_image=None,  # For future implementation
                ref_images=None,  # For future implementation
                mask_image=None,  # For future implementation
                width=config.get("width", 512),
                height=config.get("height", 512),
                cfg_scale=config.get("cfg_scale", 7.0),
                scheduler=config.get("scheduler", "default"),
                sample_method=config.get("sample_method", "default"),
                sample_steps=config.get("sample_steps", 20),
                strength=config.get("strength", 0.75),
                seed=config.get("seed", -1),
                batch_count=config.get("batch_count", 1),
                control_image=None,  # For future implementation
                control_strength=config.get("control_strength", 0.9),
            )

        return list(output)
