# Force file sync to DGX server
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

# Initialize the pipeline globally so it doesn't reload on every call
_local_pipeline = None
_model_name = None

# Models to try in order of preference (best first, fallback last)
MODELS_TO_TRY = [
    "Qwen/Qwen2.5-72B-Instruct",         # DGX Tier: Incredible quality, needs ~140GB VRAM
    "Qwen/Qwen2.5-14B-Instruct",         # Heavy Tier: Excellent quality, needs ~28GB VRAM
    "Qwen/Qwen2.5-7B-Instruct",          # Standard Tier: Great quality, needs ~14GB VRAM
    "Qwen/Qwen2.5-3B-Instruct",          # Fallback
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0" # Emergency fallback
]

def get_model_name() -> str:
    """Returns the name of the currently loaded model."""
    return _model_name or ""

def format_chat_prompt(system_msg: str, user_msg: str) -> str:
    """Format a prompt using the currently loaded model's chat template."""
    name = get_model_name()
    if "Qwen" in name:
        return (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    elif "TinyLlama" in name:
        return (
            f"<|system|>\n{system_msg}</s>\n"
            f"<|user|>\n{user_msg}</s>\n"
            f"<|assistant|>\n"
        )
    else:
        return f"{system_msg}\n\n{user_msg}\n\nResponse:\n"

def get_llm():
    """
    Returns a Local Open-Source LLM running on available hardware.
    Tries Qwen2.5-7B first (best quality), falls back to smaller models if needed.
    """
    global _local_pipeline, _model_name
    
    if _local_pipeline is None:
        # Detect hardware
        if torch.cuda.is_available():
            device = 0
            dtype = torch.float16
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        else:
            device = -1
            dtype = torch.float32
            print("No GPU detected, using CPU")
        
        # Try models in order of preference
        for model_id in MODELS_TO_TRY:
            try:
                print(f"\nAttempting to load: {model_id}...")
                
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                print(f"  Tokenizer loaded.")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True
                )
                print(f"  Model loaded. Creating pipeline...")
                
                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_new_tokens=350,
                    do_sample=False,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=50,
                    repetition_penalty=1.3,
                    return_full_text=False,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                _local_pipeline = HuggingFacePipeline(pipeline=pipe)
                _model_name = model_id
                print(f"  SUCCESS: {model_id} is ready on {'GPU' if device == 0 else 'CPU'}!")
                break
                
            except Exception as e:
                print(f"  FAILED: {model_id} -> {type(e).__name__}: {e}")
                print(f"  Trying next model...")
                continue
        
        if _local_pipeline is None:
            raise RuntimeError("FATAL: Could not load any LLM model. Check your environment.")
        
    return _local_pipeline

# ---------------------------------------------------------
# TRUE MULTIMODAL VISION (VLM)
# ---------------------------------------------------------
_vlm_model = None
_vlm_processor = None

def analyze_image_with_vlm(image_path: str, prompt: str = "Describe this image in detail. If it is a chart or graph, explain the data trends. If it is a medical scan, note any anomalies.") -> str:
    """
    True Multimodal Vision Integration.
    Upgraded to LLaVA 1.5 13B to fully utilize the DGX workstation.
    """
    global _vlm_model, _vlm_processor
    
    if _vlm_model is None:
        print("\n[DGX Upgrade] Loading True Multimodal Vision Model (LLaVA 1.5 13B)...")
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration
            
            model_id = "llava-hf/llava-1.5-13b-hf"
            
            _vlm_processor = AutoProcessor.from_pretrained(model_id)
            _vlm_model = LlavaForConditionalGeneration.from_pretrained(
                model_id, 
                torch_dtype=torch.float16, 
                low_cpu_mem_usage=True
            )
            
            if torch.cuda.is_available():
                _vlm_model = _vlm_model.to("cuda")
                
            print("SUCCESS: LLaVA 13B (VLM) is ready!")
            
        except Exception as e:
            print(f"FAILED to load LLaVA VLM: {e}")
            return ""
            
    try:
        from PIL import Image
        image = Image.open(image_path)
        print(f"LLaVA analyzing image: {image_path}...")
        
        # LLaVA specific prompt format
        llava_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"
        
        inputs = _vlm_processor(text=llava_prompt, images=image, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.to("cuda", torch.float16)
            
        generate_ids = _vlm_model.generate(**inputs, max_new_tokens=300)
        output = _vlm_processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        
        # Parse the answer out of the prompt format
        answer = output.split("ASSISTANT:")[-1].strip()
        return answer
    except Exception as e:
        print(f"LLaVA Analysis Failed for {image_path}: {e}")
        return ""
