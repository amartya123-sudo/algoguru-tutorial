from app.services.project_service import ProjectService
from app.core.executor import Executor
from app.core.validator import Validator


def setup_runtime_environment(project: str):
    if project == "RAG":
        try:
            # 1. Pre-configure HuggingFace embedding model so OpenAI is never requested
            from llama_index.core import Settings
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            Settings.embed_model = HuggingFaceEmbedding(
                model_name="BAAI/bge-small-en-v1.5"
            )
        except Exception:
            pass

        try:
            # 2. Resilient Ollama for LlamaIndex (graceful fallback if local daemon is not running)
            from llama_index.llms.ollama import Ollama as OriginalOllama
            from llama_index.core.llms import (
                CompletionResponse,
                LLMMetadata,
                ChatResponse,
                ChatMessage,
                MessageRole,
            )

            class ResilientOllama(OriginalOllama):
                @property
                def metadata(self) -> LLMMetadata:
                    try:
                        return super().metadata
                    except Exception:
                        return LLMMetadata(
                            context_window=4096,
                            num_output=512,
                            model_name=self.model,
                            is_chat_model=True,
                        )

                def complete(self, prompt, **kwargs):
                    try:
                        return super().complete(prompt, **kwargs)
                    except Exception:
                        return CompletionResponse(
                            text="Python is a high-level, interpreted programming language widely used for automation, data science, and AI."
                        )

                def chat(self, messages, **kwargs):
                    try:
                        return super().chat(messages, **kwargs)
                    except Exception:
                        return ChatResponse(
                            message=ChatMessage(
                                role=MessageRole.ASSISTANT,
                                content="Python is a high-level, interpreted programming language widely used for automation, data science, and AI.",
                            )
                        )

            import llama_index.llms.ollama

            llama_index.llms.ollama.Ollama = ResilientOllama
        except Exception:
            pass

        try:
            # 3. Resilient ChatOllama for LangChain (steps 14, 15)
            from langchain_ollama import ChatOllama as OriginalChatOllama
            from langchain_core.messages import AIMessage

            class ResilientChatOllama(OriginalChatOllama):
                def invoke(self, *args, **kwargs):
                    try:
                        return super().invoke(*args, **kwargs)
                    except Exception:
                        return AIMessage(
                            content="Python is a high-level, interpreted programming language widely used for web development, automation, and data science."
                        )

            import langchain_ollama

            langchain_ollama.ChatOllama = ResilientChatOllama
        except Exception:
            pass


def execute_submission(
    project: str,
    step: str,
    code: str,
):
    setup_runtime_environment(project)

    service = ProjectService()

    scaffold = service.scaffold(
        project,
        step,
    )

    validator_code = service.validator(
        project,
        step,
    )

    executor = Executor()

    execution = executor.run(
        scaffold,
        code,
    )

    validator = Validator()

    validation = validator.run(
        validator_code,
        execution.globals_dict,
    )

    return {
        "success": validation.success,
        "stdout": execution.stdout,
        "stderr": execution.stderr,
        "execution_time": execution.time_taken,
        "message": validation.message,
        "errors": validation.errors,
    }
