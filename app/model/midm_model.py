"""Midm 모델 구현체."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import BaseLLM


class MidmLLM(BaseLLM):
    """Midm LLM 모델 구현체."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_id: str = "K-intelligence/Midm-2.0-Mini-Instruct",
        device_map: str = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = True,
    ):
        """Midm 모델 초기화.

        Args:
            model_path: 로컬 모델 경로 (None이면 model_id 사용)
            model_id: HuggingFace 모델 ID
            device_map: 디바이스 매핑 ("auto", "cpu", "cuda" 등)
            torch_dtype: 토치 데이터 타입 ("auto", "float16", "float32" 등)
            trust_remote_code: 원격 코드 신뢰 여부
        """
        self.model_path = model_path
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code

        # 모델 경로 결정 (로컬 경로 우선)
        if model_path and Path(model_path).exists():
            self._load_path = model_path
        else:
            # 현재 디렉토리 기준으로 midm 폴더 확인
            current_dir = Path(__file__).parent
            midm_dir = current_dir / "midm"
            if midm_dir.exists() and (midm_dir / "config.json").exists():
                self._load_path = str(midm_dir)
            elif (current_dir / "config.json").exists():
                self._load_path = str(current_dir)
            else:
                self._load_path = model_id

        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self._langchain_model: Optional[BaseChatModel] = None

        # 모델 로드
        self._load_model()

    def _load_model(self) -> None:
        """모델 및 토크나이저 로드."""
        try:
            print(f"Midm 모델 로딩 중: {self._load_path}")

            # 토치 데이터 타입 변환
            dtype = None
            if self.torch_dtype == "auto":
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            elif self.torch_dtype == "float16":
                dtype = torch.float16
            elif self.torch_dtype == "float32":
                dtype = torch.float32

            # 모델 로드
            self.model = AutoModelForCausalLM.from_pretrained(
                self._load_path,
                torch_dtype=dtype,
                device_map=self.device_map,
                trust_remote_code=self.trust_remote_code,
            )

            # 토크나이저 로드
            self.tokenizer = AutoTokenizer.from_pretrained(self._load_path)

            # 디바이스 정보 확인 및 출력
            if hasattr(self.model, "device"):
                device_info = str(self.model.device)
            elif hasattr(self.model, "hf_device_map"):
                device_info = str(self.model.hf_device_map)
            else:
                # 첫 번째 파라미터의 디바이스 확인
                first_param = next(self.model.parameters(), None)
                device_info = (
                    str(first_param.device) if first_param is not None else "unknown"
                )

            print("[OK] Midm 모델 로드 완료")
            print(f"[INFO] 사용 디바이스: {device_info}")
            print(f"[INFO] 데이터 타입: {dtype}")
            if torch.cuda.is_available() and "cuda" in device_info:
                print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
                print(
                    f"[INFO] GPU 메모리: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
                )
        except Exception as e:
            error_msg = f"Midm 모델 로드 실패: {str(e)}"
            print(f"[ERROR] {error_msg}")
            raise RuntimeError(error_msg) from e

    def get_langchain_model(self) -> BaseChatModel:
        """LangChain 호환 모델 반환."""
        if self._langchain_model is None:
            # 커스텀 래퍼 사용 (langchain-huggingface의 ChatHuggingFace는 HuggingFacePipeline을 지원하지 않음)
            from langchain_core.callbacks import CallbackManagerForLLMRun
            from langchain_core.language_models import BaseChatModel
            from langchain_core.outputs import ChatGeneration, ChatResult

            class MidmLangChainWrapper(BaseChatModel):
                """Midm 모델을 LangChain 인터페이스로 래핑."""

                def __init__(self, model, tokenizer):
                    super().__init__()
                    # Pydantic v2에서는 인스턴스 변수를 object.__setattr__로 설정
                    object.__setattr__(self, "_model", model)
                    object.__setattr__(self, "_tokenizer", tokenizer)

                def _generate(
                    self,
                    messages: list[BaseMessage],
                    stop: Optional[list[str]] = None,
                    run_manager: Optional[CallbackManagerForLLMRun] = None,
                    **kwargs: Any,
                ) -> ChatResult:
                    # 메시지를 프롬프트로 변환
                    prompt = self._messages_to_prompt(messages)

                    # 토크나이징
                    tokenizer_outputs = self._tokenizer(prompt, return_tensors="pt")

                    # 모델이 사용하지 않는 파라미터 제거 (token_type_ids 등)
                    inputs = {
                        "input_ids": tokenizer_outputs["input_ids"].to(
                            self._model.device
                        )
                    }
                    if "attention_mask" in tokenizer_outputs:
                        inputs["attention_mask"] = tokenizer_outputs[
                            "attention_mask"
                        ].to(self._model.device)

                    # 생성
                    with torch.no_grad():
                        outputs = self._model.generate(
                            **inputs,
                            max_new_tokens=kwargs.get("max_new_tokens", 512),
                            temperature=kwargs.get("temperature", 0.7),
                            do_sample=kwargs.get("do_sample", True),
                            pad_token_id=self._tokenizer.eos_token_id,
                        )

                    # 디코딩
                    input_length = inputs["input_ids"].shape[1]
                    generated_text = self._tokenizer.decode(
                        outputs[0][input_length:],
                        skip_special_tokens=True,
                    )

                    # 생성된 텍스트에서 이전 대화 내용 제거
                    # "Human:" 또는 "Assistant:" 패턴이 있으면 그 이후만 추출
                    import re

                    cleaned_text = generated_text

                    # 마지막 "Assistant:" 이후의 내용만 추출
                    assistant_match = re.search(
                        r"Assistant:\s*(.+?)(?:\nHuman:|$)", generated_text, re.DOTALL
                    )
                    if assistant_match:
                        cleaned_text = assistant_match.group(1).strip()
                    else:
                        # "Human:" 패턴이 있으면 그 이전까지만 추출
                        human_match = re.search(
                            r"(.+?)(?:\nHuman:)", generated_text, re.DOTALL
                        )
                        if human_match:
                            cleaned_text = human_match.group(1).strip()
                        else:
                            # 첫 번째 줄만 사용 (간단한 응답의 경우)
                            cleaned_text = generated_text.split("\n")[0].strip()

                    # 빈 응답 방지
                    if not cleaned_text:
                        cleaned_text = generated_text.strip()

                    # ChatResult 생성
                    message = AIMessage(content=cleaned_text)
                    generation = ChatGeneration(message=message)
                    return ChatResult(generations=[generation])

                def _messages_to_prompt(self, messages: list[BaseMessage]) -> str:
                    """메시지를 프롬프트로 변환."""
                    prompt_parts = []
                    for msg in messages:
                        if isinstance(msg, SystemMessage):
                            prompt_parts.append(f"System: {msg.content}")
                        elif isinstance(msg, HumanMessage):
                            prompt_parts.append(f"Human: {msg.content}")
                        elif isinstance(msg, AIMessage):
                            prompt_parts.append(f"Assistant: {msg.content}")
                    # 마지막에 Assistant: 만 추가 (이전 대화 반복 방지)
                    return "\n".join(prompt_parts) + "\nAssistant:"

                @property
                def _llm_type(self) -> str:
                    return "midm"

            self._langchain_model = MidmLangChainWrapper(self.model, self.tokenizer)

        return self._langchain_model

    def invoke(self, prompt: str, **kwargs) -> str:
        """프롬프트 실행 및 응답 반환."""
        if not self.model or not self.tokenizer:
            raise RuntimeError("모델이 로드되지 않았습니다.")

        try:
            # 토크나이징
            tokenizer_outputs = self.tokenizer(prompt, return_tensors="pt")

            # 모델이 사용하지 않는 파라미터 제거 (token_type_ids 등)
            inputs = {"input_ids": tokenizer_outputs["input_ids"].to(self.model.device)}
            if "attention_mask" in tokenizer_outputs:
                inputs["attention_mask"] = tokenizer_outputs["attention_mask"].to(
                    self.model.device
                )

            # 생성 파라미터
            max_new_tokens = kwargs.get("max_new_tokens", 512)
            temperature = kwargs.get("temperature", 0.7)
            do_sample = kwargs.get("do_sample", True)

            # 생성
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # 디코딩
            input_length = inputs["input_ids"].shape[1]
            generated_text = self.tokenizer.decode(
                outputs[0][input_length:], skip_special_tokens=True
            )

            return generated_text.strip()
        except Exception as e:
            error_msg = f"텍스트 생성 실패: {str(e)}"
            raise RuntimeError(error_msg) from e

    def stream(self, prompt: str, **kwargs):
        """스트리밍 응답 생성."""
        # 간단한 구현: invoke 결과를 청크로 나누어 반환
        response = self.invoke(prompt, **kwargs)
        for chunk in response.split():
            yield chunk + " "

    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보 반환."""
        return {
            "model_type": "midm",
            "model_path": self._load_path,
            "model_id": self.model_id,
            "device": str(self.model.device) if self.model else None,
            "dtype": str(self.model.dtype) if self.model else None,
        }
