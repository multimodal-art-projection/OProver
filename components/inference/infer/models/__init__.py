import importlib
import os

class ModelLoader:
    def __init__(self, model_name, config, use_accel=False):
        self.model_name = model_name
        self.config = config
        self.use_accel = use_accel
        self._model = None

    def _lazy_import(self, module_name, func_name):
        if module_name.startswith('.'):
            module_name = __package__ + module_name
        module = importlib.import_module(module_name)
        return getattr(module, func_name)

    def load_model(self):
        if self._model is None:
            load_func = self._lazy_import(self.config['load'][0], self.config['load'][1])
            if 'api' in self.config.get('call_type'):
                self._model = load_func(
                    self.config['model_path_or_name'], 
                    self.config['base_url'], 
                    self.config['api_key'], 
                    self.config['model'],
                    self.config['call_type']
                )
            else:
                self._model = load_func(self.model_name, self.config, self.use_accel)
        return self._model

    @property
    def model(self):
        return self.load_model()

    @property
    def infer(self):
        return self._lazy_import(self.config['infer'][0], self.config['infer'][1])

class ModelRegistry:
    def __init__(self):
        self.models = {}
        # Default config template, used when model is not found
        self.default_config_template = {
            'load': ('.hf_causallm_chat', 'load_model'),
            'infer': ('.hf_causallm_chat', 'infer'),
            'call_type': 'local',
            'tp': 8,
        }

    def register_model(self, name, config):
        """Register a model configuration."""
        resolved = dict(config)
        path = resolved.get('model_path_or_name')
        if isinstance(path, str) and '${' in path:
            resolved['model_path_or_name'] = os.path.expandvars(path)
        self.models[name] = ModelLoader(name, resolved, use_accel=False)

    def _generate_model_name_from_path(self, path):
        """Extract last two directories from the absolute path, joined by underscore, as the model name.

        e.g: ${OPROVER_MODEL_ROOT}/oprover-cpt/run-name/iter_15000_hf
        returns: run-name_iter_15000_hf
        """
        path = path.rstrip('/')
        parts = path.split('/')
        if len(parts) >= 2:
            return f"{parts[-2]}_{parts[-1]}"
        else:
            return parts[-1] if parts else "unknown_model"

    def _create_config_from_path(self, model_path):
        """Create a temporary config from an absolute path."""
        config = self.default_config_template.copy()
        config['model_path_or_name'] = model_path
        return config

    def _handle_missing_model(self, choice):
        """Handle a model not found in registry: auto-create config if it is an absolute path."""
        # Check if it is an absolute path
        if choice.startswith('/'):
            print(f"[ModelRegistry] Model '{choice}' not found in registry.")
            print(f"[ModelRegistry] Detected absolute path, creating temporary config...")
            
            # Generate a new model name
            new_model_name = self._generate_model_name_from_path(choice)
            print(f"[ModelRegistry] Generated model name: {new_model_name}")
            
            # Create temporary config
            temp_config = self._create_config_from_path(choice)
            print(f"[ModelRegistry] Using config: {temp_config}")
            
            # Register temporary config
            self.register_model(new_model_name, temp_config)
            
            # Also register under the original path as key for easier later use
            self.register_model(choice, temp_config)
            
            return choice
        else:
            raise ValueError(f"Model choice '{choice}' is not supported and not an absolute path.")

    def load_model(self, choice, use_accel=False):
        """Load a model based on the choice."""
        if choice not in self.models:
            # Try to handle model not found
            choice = self._handle_missing_model(choice)
        
        self.models[choice].use_accel = use_accel
        return self.models[choice].model

    def infer(self, choice):
        """Get the inference function for a given model."""
        if choice not in self.models:
            # Try to handle model not found
            choice = self._handle_missing_model(choice)
        
        return self.models[choice].infer

# Initialize model registry
model_registry = ModelRegistry()

# Configuration of models
model_configs = {
    ####### APi models #######
    'gpt-4o-2024-11-20': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'GPT4o',
        'base_url': '',
        'api_key': '',
        'model': 'gpt-4o-2024-11-20',
        'call_type': 'api_chat'
    },
    'gpt-4o-2024-08-06': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'GPT4o-2024-08-06',
        'base_url': '',
        'api_key': '',
        'model': 'gpt-4o-2024-08-06',
        'call_type': 'api_chat'
    },
    'claude-3-5-sonnet-20241022': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Claude-3-5-Sonnet-20241022',
        'base_url': '',
        'api_key': '',
        'model': 'claude-3-5-sonnet-20241022',
        'call_type': 'api_chat'
    },
    'o1-mini': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'o1-mini',
        'base_url': '',
        'api_key': '',
        'model': 'o1-mini',
        'call_type': 'api_chat'
    },
    'gemini-1.5-pro-002': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Gemini-1.5-pro-002',
        'base_url': '',
        'api_key': '',
        'model': 'gemini-1.5-pro-002',
        'call_type': 'api_chat'
    },
    'gpt-4-turbo-2024-04-09': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'GPT4',
        'base_url': '',
        'api_key': '',
        'model': 'gpt-4-turbo',
        'call_type': 'api_chat'
    },
    'claude-3-5-sonnet-20240620': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Claude-3-5-Sonnet-20240620',
        'base_url': '',
        'api_key': '',
        'model': 'claude-3-5-sonnet-20240620',
        'call_type': 'api_chat'
    },
    'gemini-2.0-flash-exp': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Gemini-2.0-Flash-Exp',
        'base_url': '',
        'api_key': '',
        'model': 'gemini-2.0-flash-exp',
        'call_type': 'api_chat'
    },
    'Llama-3.1-405B': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.1-405B',
        'base_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'none',
        'model': 'meta-llama/Llama-3.1-405B',
        'call_type': 'api_base'
    },
    'Llama-3.1-405B-Instruct': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.1-405B-Instruct',
        'base_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'none',
        'model': 'meta-llama/Llama-3.1-405B-Instruct',
        'call_type': 'api_chat'
    },
    'o3-mini-2025-01-31': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'o3-mini-2025-01-31',
        'base_url': '',
        'api_key': '',
        'model': 'o3-mini-2025-01-31',
        'call_type': 'api_chat'
    },
    'Doubao-1.5-pro-32k-250115': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Doubao-1.5-pro-32k-250115',
        'base_url': "", 
        'api_key': "",
        'model': "",
        'call_type': 'api_chat'
    },
    'DeepSeek-V3': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'DeepSeek-V3',
        'base_url': '',
        'api_key': '',
        'model': 'deepseek-chat',
        'call_type': 'api_chat'
    },
    'DeepSeek-R1': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'DeepSeek-R1',
        'base_url': '',
        'api_key': '',
        'model': 'deepseek-reasoner',
        'call_type': 'api_chat'
    },
    'claude-3-7-sonnet-20250219': {
        'load': ('.anthropic_api', 'load_model'),
        'infer': ('.anthropic_api', 'infer'),
        'model_path_or_name': 'claude-3-7-sonnet-20250219',
        'base_url': '',
        'api_key': '',
        'model': 'claude-3-7-sonnet-20250219',
        'call_type': 'api_chat'
    },

    ####### Local Language Aligned models #######
    'phi-4': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'microsoft/phi-4',
        'call_type': 'local',
        'tp': 8
    },
    'granite-3.1-8b-instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'ibm-granite/granite-3.1-8b-instruct',
        'call_type': 'local',
        'tp': 8
    },
    'granite-3.1-2b-instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'ibm-granite/granite-3.1-2b-instruct',
        'call_type': 'local',
        'tp': 8
    },
    'QwQ-32B-Preview': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/QwQ-32B-Preview',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-0.5B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-0.5B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-1.5B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-1.5B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-3B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-3B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-7B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-7B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-14B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-14B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-32B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-32B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-72B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-72B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'K2-Chat': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'LLM360/K2-Chat',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-2b-it': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'google/gemma-2-2b-it',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-9b-it': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'google/gemma-2-9b-it',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-27b-it': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'google/gemma-2-27b-it',
        'call_type': 'local',
        'tp': 8
    },
    'Llama-3.1-8B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '/mnt/hdfs/kaijing/StabilizerGPT-0626/StabilizerGPT-0620/StabilizerGPT/models/Llama-3.1-8B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Llama-3.1-70B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.1-70B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Llama-3.3-70B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.3-70B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-6B-Chat': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-6B-Chat',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-9B-Chat': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-9B-Chat',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-34B-Chat': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-34B-Chat',
        'call_type': 'local',
        'tp': 8
    },
    'MAP-Neo-7B-Instruct-v0.1': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'm-a-p/neo_7b_instruct_v0.1',
        'call_type': 'local',
        'tp': 8
    },
    'Mistral-7B-Instruct-v0.3': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'mistralai/Mistral-7B-Instruct-v0.3',
        'call_type': 'local',
        'tp': 8
    },
    'Mistral-Large-Instruct-2411': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'mistralai/Mistral-Large-Instruct-2411',
        'call_type': 'local',
        'tp': 8
    },
    'Mistral-Small-Instruct-2409': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'mistralai/Mistral-Small-Instruct-2409',
        'call_type': 'local',
        'tp': 8
    },
    'Mixtral-8x22B-Instruct-v0.1': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'mistralai/Mixtral-8x22B-Instruct-v0.1',
        'call_type': 'local',
        'tp': 8
    },
    'Mixtral-8x7B-Instruct-v0.1': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'mistralai/Mixtral-8x7B-Instruct-v0.1',
        'call_type': 'local',
        'tp': 8
    },
    'OLMo-2-1124-13B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'allenai/OLMo-2-1124-13B-Instruct',
        'call_type': 'local',
        'tp': 8
    },
    'OLMo-2-1124-7B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': 'allenai/OLMo-2-1124-7B-Instruct',
        'call_type': 'local',
        'tp': 8
    },

    ####### Local Language Base models #######
    'Qwen2.5-0.5B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-0.5B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-1.5B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-1.5B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-3B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-3B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-7B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-7B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-14B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-14B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-32B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-32B',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-72B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'Qwen/Qwen2.5-72B',
        'call_type': 'local',
        'tp': 8
    },
    'K2': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'LLM360/K2',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-2b': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'google/gemma-2-2b',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-9b': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'google/gemma-2-9b',
        'call_type': 'local',
        'tp': 8
    },
    'gemma-2-27b': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'google/gemma-2-27b',
        'call_type': 'local',
        'tp': 8
    },
    'Llama-3.1-8B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.1-8B',
        'call_type': 'local',
        'tp': 8
    },
    'Llama-3.1-70B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'meta-llama/Llama-3.1-70B',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-6B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-6B',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-9B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-9B',
        'call_type': 'local',
        'tp': 8
    },
    'Yi-1.5-34B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': '01-ai/Yi-1.5-34B',
        'call_type': 'local',
        'tp': 8
    },
    'MAP-Neo-7B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'm-a-p/neo_7b',
        'call_type': 'local',
        'tp': 8
    },
    'Mistral-7B-v0.3': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'mistralai/Mistral-7B-v0.3',
        'call_type': 'local',
        'tp': 8
    },
    'Mixtral-8x22B-v0.1': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'mistralai/Mixtral-8x22B-v0.1',
        'call_type': 'local',
        'tp': 8
    },
    'Mixtral-8x7B-v0.1': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'mistralai/Mixtral-8x7B-v0.1',
        'call_type': 'local',
        'tp': 8
    },
    'OLMo-2-1124-13B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'allenai/OLMo-2-1124-13B',
        'call_type': 'local',
        'tp': 8
    },
    'OLMo-2-1124-7B': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'allenai/OLMo-2-1124-7B',
        'call_type': 'local',
        'tp': 8
    },
    'granite-3.1-2b-base': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'ibm-granite/granite-3.1-2b-base',
        'call_type': 'local',
        'tp': 8
    },
    'granite-3.1-8b-base': {
        'load': ('.hf_causallm_base', 'load_model'),
        'infer': ('.hf_causallm_base', 'infer'),
        'model_path_or_name': 'ibm-granite/granite-3.1-8b-base',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-7B-Instruct-SFT': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/happzy2633/Qwen2.5-7B-Instruct-SFT',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen2.5-7B-Instruct-SFT-RL': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/happzy2633/Qwen2.5-7B-Instruct-SFT-RL',
        'call_type': 'local',
        'tp': 8
    },
    'Qwen3-8B-RL': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/happzy2633/Qwen3-8B-RL',
        'call_type': 'local',
        'tp': 8
    },
    'DeepSeek-Prover-V2-7B': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/DeepSeek-Prover-V2-7B',
        'call_type': 'local',
        'tp': 8
    },
    'DeepSeek-Prover-V2-7B-online': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'DeepSeek-Prover-V2-7B',
        'base_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'none',
        'model': 'DeepSeek-Prover-V2-7B',
        'call_type': 'api_chat'
    },
    'Goedel-Prover-V2-8B': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Goedel-Prover-V2-8B',
        'call_type': 'local',
        'tp': 8
    },
    'Goedel-Prover-V2-8B-online': {
        'load': ('.openai_api', 'load_model'),
        'infer': ('.openai_api', 'infer'),
        'model_path_or_name': 'Goedel-Prover-V2-8B',
        'base_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'none',
        'model': 'Goedel-Prover-V2-8B',
        'call_type': 'api_chat'
    },
    'Goedel-Prover-V2-32B': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Goedel-Prover-V2-32B',
        'call_type': 'local',
        'tp': 8
    },
    'Kimina-Prover-72B': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Kimina-Prover-72B',
        'call_type': 'local',
        'tp': 8,
        'max_model_len': 131072
    },
    'Qwen2.5-VL-7B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Qwen2.5-VL-7B-Instruct',
        'call_type': 'local',
        'tp': 8,
    },
    'Qwen2.5-VL-3B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Qwen2.5-VL-3B-Instruct',
        'call_type': 'local',
        'tp': 8,
    },
    'Qwen2.5-VL-72B-Instruct': {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/Qwen2.5-VL-72B-Instruct',
        'call_type': 'local',
        'tp': 8,
    },
    "qwen3-base-sft": {
        'load': ('.hf_causallm_chat', 'load_model'),
        'infer': ('.hf_causallm_chat', 'infer'),
        'model_path_or_name': '${OPROVER_MODEL_ROOT}/oprover-qwen3-base-sft',
        'call_type': 'local',
        'tp': 8,
    },
}

# # Register all models
# for model_name, config in model_configs.items():
#     model_registry.register_model(model_name, config)

def load_model(choice, use_accel=False, model_path=None):
    """Load a specific model based on the choice.
    
    Args:
        choice: model name (for identification and logging)
        use_accel: whether to use acceleration
        model_path: optional absolute path to model, overrides config path if provided
    """
    # Clean up model_path, strip any surrounding quotes
    if model_path:
        model_path = model_path.strip().strip('"').strip("'")
    
    # If found in config
    if choice in model_configs:
        config = model_configs[choice].copy()
        # If model_path is provided, override config path
        if model_path:
            print(f"[load_model] Using custom model_path: {model_path}")
            config['model_path_or_name'] = model_path
        model_registry.register_model(choice, config)
    # If not in config but model_path is provided
    elif model_path:
        print(f"[load_model] Model '{choice}' not in config, using model_path: {model_path}")
        config = model_registry.default_config_template.copy()
        config['model_path_or_name'] = model_path
        model_registry.register_model(choice, config)
    # If neither, let ModelRegistry handle it (compatible with old absolute path mode)
    
    return model_registry.load_model(choice, use_accel)

def infer(choice, model_path=None):
    """Get the inference function for a specific model.
    
    Args:
        choice: model name (for identification and logging)
        model_path: optional absolute path to model, overrides config path if provided
    """
    # Clean up model_path, strip any surrounding quotes
    if model_path:
        model_path = model_path.strip().strip('"').strip("'")
    
    # If found in config
    if choice in model_configs:
        config = model_configs[choice].copy()
        # If model_path is provided, override config path
        if model_path:
            print(f"[infer] Using custom model_path: {model_path}")
            config['model_path_or_name'] = model_path
        # Only register if not yet registered
        if choice not in model_registry.models:
            model_registry.register_model(choice, config)
    # If not in config but model_path is provided
    elif model_path:
        print(f"[infer] Model '{choice}' not in config, using model_path: {model_path}")
        config = model_registry.default_config_template.copy()
        config['model_path_or_name'] = model_path
        if choice not in model_registry.models:
            model_registry.register_model(choice, config)
    # If neither, let ModelRegistry handle it (compatible with old absolute path mode)
    
    return model_registry.infer(choice)

