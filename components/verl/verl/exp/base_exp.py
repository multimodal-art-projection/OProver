#!/usr/bin/env python3
"""
Base Experiment Configuration for verl

Mirrors steptron.exp.base_exp.BaseExp, adapted for verl + torchrun.
"""

import os
import sys
import traceback
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .resource_config import ResourceConfig


class BaseExp:
    """
    
    """
    
    def __init__(self, **kwargs):
        """Initialize config."""
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def update_from_args(self, args=None):
        """
        
        Args:
            args: CLI args, e.g. ['trainer.lr=1e-4', 'data.batch_size=32'].
        """
        if args is None:
            args = sys.argv[1:]
        
        for arg in args:
            if '=' not in arg:
                continue
            
            key, value = arg.split('=', 1)
            
            keys = key.split('.')
            target = self
            
            for k in keys[:-1]:
                if not hasattr(target, k):
                    setattr(target, k, type('Config', (), {})())
                target = getattr(target, k)
            
            parsed_value = self._parse_value(value)
            setattr(target, keys[-1], parsed_value)
        
        if hasattr(self, '_post_update'):
            self._post_update()
    
    def _parse_value(self, value):
        """Parse a config value."""
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        if value.startswith('[') and value.endswith(']'):
            return value
        
        try:
            if '.' in value or 'e' in value.lower():
                return float(value)
            return int(value)
        except ValueError:
            pass
        
        return value
    
    def sanity_check(self):
        """
        
        Returns:
            None if OK, error message string if fail
        """
        try:
            required_attrs = ['nproc_per_node']
            for attr in required_attrs:
                if not hasattr(self, attr):
                    return f"Missing required config: {attr}"
            
            self._check_config()
            
            return None
        except Exception as e:
            tb = traceback.format_exception(type(e), e, e.__traceback__)
            return "\n".join(tb[-2:])
    
    def _check_config(self):
        """Subclasses can override for custom checks."""
        pass
    
    def build_torchrun_command(self, node_rank: Optional[int] = None):
        """
        
        Args:
        
        Returns:
        """
        if hasattr(self, 'resource_cfg'):
            cmd = self.resource_cfg.build_torchrun_args(node_rank)
        else:
            cmd = [
                "torchrun",
                "--standalone",
                "--nnodes=1",
                f"--nproc_per_node={self.nproc_per_node}",
            ]
        
        cmd.extend(["-m", "verl.trainer.fsdp_sft_trainer"])
        
        config_dict = self.to_hydra_overrides()
        for key, value in config_dict.items():
            cmd.append(f"{key}={value}")
        
        return cmd
    
    def to_hydra_overrides(self):
        """Convert the config to Hydra overrides."""
        overrides = {}
        
        for attr_name in dir(self):
            if attr_name.startswith('_'):
                continue
            if attr_name in ['to_hydra_overrides', 'build_torchrun_command', 
                           'sanity_check', 'update_from_args', 'print_summary',
                           'get_environment', 'nproc_per_node', 'name', 'version',
                           'description', 'env']:
                continue
            
            attr = getattr(self, attr_name)
            if callable(attr):
                continue
            
            if hasattr(attr, '__dict__') and not isinstance(attr, (str, int, float, bool, list, tuple)):
                for sub_key in dir(attr):
                    if sub_key.startswith('_'):
                        continue
                    sub_value = getattr(attr, sub_key)
                    if callable(sub_value):
                        continue
                    
                    if sub_key.startswith('+'):
                        actual_key = sub_key[1:]
                        overrides[f"+{attr_name}.{actual_key}"] = self._format_value(sub_value)
                    else:
                        overrides[f"{attr_name}.{sub_key}"] = self._format_value(sub_value)
            else:
                overrides[attr_name] = self._format_value(attr)
        
        return overrides
    
    def _format_value(self, value):
        """Format a config value as a Hydra string."""
        if isinstance(value, bool):
            return str(value).lower()
        elif isinstance(value, list):
            return str(value).replace(' ', '')
        elif isinstance(value, str) and ' ' in value:
            return f"'{value}'"
        return str(value)
    
    def get_environment(self):
        """Get environment variables."""
        env = os.environ.copy()
        
        if hasattr(self, 'env') and isinstance(self.env, dict):
            for key, value in self.env.items():
                env[key] = str(value)
        
        return env
    
    def print_summary(self):
        """Print a config summary."""
        print("\n" + "=" * 80)
        print("Experiment Configuration Summary")
        print("=" * 80)
        
        if hasattr(self, 'name'):
            print(f"Name: {self.name}")
        
        print(f"GPU count: {self.nproc_per_node}")
        
        if hasattr(self, 'data'):
            print("\nData config:")
            for key in ['train_files', 'val_files']:
                if hasattr(self.data, key):
                    print(f"  {key}: {getattr(self.data, key)}")
        
        if hasattr(self, 'model'):
            print("\nModel config:")
            for key in ['partial_pretrain', 'tokenizer_path']:
                if hasattr(self.model, key):
                    value = getattr(self.model, key)
                    display_key = key.replace('+', '')
                    print(f"  {display_key}: {value}")
        
        if hasattr(self, 'trainer'):
            print("\nTraining config:")
            for key in ['total_training_steps', 'save_freq', 'test_freq', 'default_local_dir']:
                if hasattr(self.trainer, key):
                    print(f"  {key}: {getattr(self.trainer, key)}")
        
        print("=" * 80)


def sanity_check(exp: BaseExp):
    """
    
    Mirrors steptron.exp.base_exp.sanity_check.
    
    Args:
        exp: BaseExp instance.
    
    Returns:
        None if OK, error message if fail
    """
    try:
        return exp.sanity_check()
    except Exception as e:
        tb = traceback.format_exception(type(e), e, e.__traceback__)
        return "\n".join(tb[-2:])

