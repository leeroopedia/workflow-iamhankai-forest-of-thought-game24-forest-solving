"""LLM inference pipeline for Game24 solver.

Wraps HuggingFace ``transformers.pipeline`` for text-generation, with optional
confidence-based self-correction.
"""

import logging
import os
import time
from typing import Optional

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# System prompts used for different model families
SYSTEM_PROMPTS = {
    "mistral": {
        "role": "system",
        "content": "You are a pirate chatbot who always responds in pirate speak!",
    },
    "qwen": {
        "role": "system",
        "content": "Please reason step by step, and put your final answer within \\boxed{}.",
    },
}


class Pipeline:
    """Local LLM inference wrapper with optional self-correction.

    For the Game24 task, this always uses the HuggingFace text-generation
    pipeline (not direct model loading), with sampling enabled.

    Args:
        model_id: HuggingFace model path or identifier.
        model_type: Model architecture hint. Auto-detected from model name
            if not provided. One of ``"llama"``, ``"qwen"``, ``"glm"``,
            ``"deepseek"``.
        correction: Whether to enable confidence-based self-correction.
        correct_threshold: Log-probability threshold below which
            self-correction is triggered.
        task: Task name. Use ``"game24"`` for the Game24 workflow.
    """

    def __init__(
        self,
        model_id: str = "",
        model_type: str = "llama",
        correction: bool = False,
        correct_threshold: float = -1.0,
        task: str = "game24",
    ) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = os.path.basename(self.model_id).lower()
        self.correction = correction
        self.correct_threshold = correct_threshold
        self.task = task

        # Auto-detect model type from name
        if "qwen" in self.model_name:
            self.model_type = "qwen"
        elif "llama" in self.model_name:
            self.model_type = "llama"
        elif "glm" in self.model_name:
            self.model_type = "glm"
        elif "deepseek" in self.model_name:
            self.model_type = "deepseek"
        else:
            self.model_type = model_type

        logger.info("Loading model weights from %s ...", self.model_id)

        # Game24 always uses text-generation pipeline
        if self.model_type == "mistral" or self.task == "game24":
            self.pipeline = transformers.pipeline(
                "text-generation",
                model=self.model_id,
                model_kwargs={"torch_dtype": torch.float16},
                device_map="auto",
                trust_remote_code=True,
            )
            self._tokenizer = self.pipeline.tokenizer
            self._model = None
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map="auto",
            ).eval()
            self.pipeline = None

        self.infer_times: int = 0
        self.tokens_per_second_sum: float = 0.0
        logger.info("Model loaded successfully.")

    def get_respond(
        self, messages: list[dict] | str, max_length: int = 1024
    ) -> tuple[str, float]:
        """Generate a response from the model.

        Args:
            messages: Either a list of chat messages (dicts with "role" and
                "content") or a plain prompt string.
            max_length: Maximum new tokens to generate.

        Returns:
            Tuple of (response_text, confidence_score). Confidence is 0 for
            pipeline-based generation (Game24) or an average log-probability
            for direct model generation.
        """
        self.infer_times += 1

        if self.model_type == "mistral" or self.task == "game24":
            return self._respond_pipeline(messages, max_length)
        elif self.model_type == "llama":
            return self._respond_llama(messages, max_length)
        elif self.model_type == "qwen":
            return self._respond_qwen(messages, max_length)
        elif self.model_type == "deepseek":
            return self._respond_deepseek(messages, max_length)
        else:
            return self._respond_pipeline(messages, max_length)

    def _respond_pipeline(
        self, messages: list[dict] | str, max_length: int = 1024
    ) -> tuple[str, float]:
        """Generate using the HuggingFace text-generation pipeline."""
        cur_system_prompt = SYSTEM_PROMPTS["mistral"]
        if isinstance(messages, list):
            messages = [cur_system_prompt] + messages

        terminators = [self.pipeline.tokenizer.eos_token_id]
        eot_id = self.pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != self.pipeline.tokenizer.unk_token_id:
            terminators.append(eot_id)

        try:
            outputs = self.pipeline(
                messages,
                max_new_tokens=max_length,
                eos_token_id=terminators,
                temperature=0.95,
                do_sample=True,
                pad_token_id=self.pipeline.tokenizer.eos_token_id,
            )
        except ValueError as e:
            if "Input length of input_ids is" in str(e):
                input_length = int(
                    str(e).split("Input length of input_ids is ")[1].split(",")[0]
                )
                max_length = input_length + 100
                outputs = self.pipeline(
                    messages,
                    max_new_tokens=max_length,
                    eos_token_id=terminators,
                    temperature=0.95,
                    do_sample=True,
                    pad_token_id=self.pipeline.tokenizer.eos_token_id,
                )
            else:
                raise
        except Exception as e:
            logger.error("Unexpected error during generation: %s", e)
            return "", -10

        response = (
            outputs[0]["generated_text"][len(messages):]
            .split("Input:")[0]
            .strip()
        )
        return response, 0

    def _respond_llama(
        self, messages: list[dict], max_new_tokens: int = 1024
    ) -> tuple[str, float]:
        """Generate using direct Llama model."""
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)

        with torch.no_grad():
            try:
                generated_ids = self._model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
            except Exception:
                return "", -10

            generated_ids, avg_conf = self._self_correction(messages, generated_ids)
            outputs = generated_ids[:, inputs["input_ids"].shape[1] :]
            response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)

        return response, avg_conf

    def _respond_qwen(
        self, messages: list[dict], max_length: int = 1024
    ) -> tuple[str, float]:
        """Generate using Qwen model."""
        messages[0]["content"] = messages[0]["content"].split(
            "The response should begin with "
        )[0]
        cur_system_prompt = SYSTEM_PROMPTS["qwen"]
        messages = [cur_system_prompt] + messages
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self.device)
        generated_ids = self._model.generate(
            **inputs, max_new_tokens=2048, do_sample=True, top_p=0.8, temperature=0.7
        )
        generated_ids, avg_conf = self._self_correction(messages, generated_ids)
        outputs = generated_ids[:, inputs["input_ids"].shape[1] :]
        response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response, avg_conf

    def _respond_deepseek(
        self, messages: list[dict], max_length: int = 1024
    ) -> tuple[str, float]:
        """Generate using DeepSeek model."""
        if "The response should begin with" in messages[0]["content"]:
            messages[0]["content"] = messages[0]["content"].split(
                "The response should begin with "
            )[0]
            messages[0]["content"] += (
                '\nPlease reason step by step, and put your final answer within \\boxed{}."'
            )
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self._tokenizer([text], return_tensors="pt").to(self.device)
        generated_ids = self._model.generate(**model_inputs, max_new_tokens=1024)

        if self.correction:
            generated_ids, _ = self._self_correction(messages, generated_ids)
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(
                model_inputs.input_ids, generated_ids
            )
        ]
        response = self._tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return response, 0

    def _self_correction(
        self, messages: list[dict], generated_ids: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Apply confidence-based self-correction.

        Re-generates the response if the average log-probability is below
        the correction threshold, and keeps the version with higher confidence.

        Args:
            messages: Original chat messages.
            generated_ids: Token IDs of the initial generation.

        Returns:
            Tuple of (possibly updated token IDs, average confidence).
        """
        input_ids = generated_ids[:, :-1]
        with torch.no_grad():
            outputs = self._model(input_ids)
            logits = outputs.logits

        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        gen_log_probs = torch.gather(
            log_probs, 2, generated_ids[:, 1:].unsqueeze(-1)
        ).squeeze(-1)
        average_confidence = gen_log_probs.mean().item()

        if self.correction and average_confidence < self.correct_threshold:
            ans_format = (
                r'"[Final Answer] The answer is [answer] \n#### [answer]"'
            )
            query = (
                f"Please refine the your answer according to your Reflection or "
                f"Feedback. The response should begin with [reasoning process]..."
                f"[Verification]... and end with end with {ans_format}\n"
                f"Let's think step by step."
            )
            messages[0]["content"] = (
                messages[0]["content"].split("Please reason step by step")[0].strip()
                + query
            )

            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            model_inputs = self._tokenizer([text], return_tensors="pt").to(self.device)
            new_generated_ids = self._model.generate(
                **model_inputs, max_new_tokens=1024
            )

            new_input_ids = new_generated_ids[:, :-1]
            with torch.no_grad():
                new_outputs = self._model(new_input_ids)
                new_logits = new_outputs.logits

            new_log_probs = torch.nn.functional.log_softmax(new_logits, dim=-1)
            new_gen_log_probs = torch.gather(
                new_log_probs, 2, new_generated_ids[:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            new_avg_conf = new_gen_log_probs.mean().item()

            if new_avg_conf > average_confidence:
                average_confidence = new_avg_conf
                generated_ids = new_generated_ids

        return generated_ids, average_confidence

    def generate(
        self,
        prompt: str,
        history: Optional[list] = None,
        truncate: bool = True,
        max_new_tokens: int = 1024,
    ) -> str:
        """Convenience wrapper: generate text from a plain string prompt.

        This is the primary interface used by the BFS search functions.

        Args:
            prompt: The text prompt to send to the model.
            history: Unused; kept for API compatibility.
            truncate: Unused; kept for API compatibility.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            Generated text string.
        """
        content, _ = self.get_respond(prompt, max_new_tokens)
        return content
