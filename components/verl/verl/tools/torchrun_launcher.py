#!/usr/bin/env python3
"""
Torchrun Launcher for verl

Mirrors steptron/tools/rlaunch_run.py exactly; uses rlaunch to launch training
"""

import os
import sys
import argparse
import importlib.util
from pathlib import Path
from uuid import uuid4

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))


class TorchrunLauncher:
    """
    Torchrun launcher
    
    Mirrors steptron exactly: RlaunchRun
    """
    
    def run(self):
        """Main entry, corresponds to RlaunchRun.run()"""
        args, extra_args = self.parse_args()
        
        # Load config file and get Exp object (mirrors steptron logic）
        # Use dynamic import to avoid importing entire verl package
        spec = importlib.util.spec_from_file_location(
            "general", project_root / "verl" / "utils" / "general.py"
        )
        general_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(general_module)
        get_object_from_file = general_module.get_object_from_file
        
        spec2 = importlib.util.spec_from_file_location(
            "base_exp", project_root / "verl" / "exp" / "base_exp.py"
        )
        base_exp_module = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(base_exp_module)
        BaseExp = base_exp_module.BaseExp
        sanity_check = base_exp_module.sanity_check
        
        exp: BaseExp = get_object_from_file(args.exp, "Exp")()
        
        # Apply CLI overrides (mirrors steptron update_from_args）
        exp.update_from_args(extra_args)
        
        # Config sanity check (mirrors steptron sanity_check）
        err = sanity_check(exp)
        if err is not None:
            input(f"⛔ Sanity Check Fail ⛔:\n{err}\n\npress enter to ignore and continue")
        
        # Build command (mirrors steptron command）
        command = " ".join([args.exp] + extra_args)
        
        # Get charged_group (mirrors steptron args）
        # CLI arg takes priority; fall back to value from config file
        if args.charged_group is not None:
            charged_group = args.charged_group
        elif hasattr(exp, 'resource_cfg') and hasattr(exp.resource_cfg, 'charged_group'):
            charged_group = exp.resource_cfg.charged_group
            print(f"📋 Using config file value: charged_group: {charged_group}")
        else:
            # If neither set, use default:
            charged_group = "buffer"
            print(f"⚠️  charged_group not set, using default:: {charged_group}")
        
        # Launch task (mirrors steptron spawn_tasks）
        self.spawn_tasks(exp, command, charged_group)
    
    def spawn_tasks(self, exp, command: str, charged_group: str):
        """
        Start distributed training (using rlaunch)
        
        Mirror steptron.utils.stepmind.spawn_tasks()
        
        Args:
            exp: BaseExp instance
            command: command string (config file path + args）
            charged_group: charged group
        """
        # Check for resource_cfg
        if not hasattr(exp, 'resource_cfg'):
            print("❌ Error: exp config must define resource_cfg (ResourceConfig)")
            sys.exit(1)
        
        resource_cfg = exp.resource_cfg
        
        # Generate EXP_ID (mirrors steptron logic）
        exp_id = str(uuid4())[:5]
        resource_cfg.envs["EXP_ID"] = exp_id
        
        # Print resource config
        print("\n" + "=" * 80)
        print("🚀 Start distributed training (using rlaunch）")
        print("=" * 80)
        resource_cfg.print_summary()
        exp.print_summary()
        
        # Import RlaunchController
        spec = importlib.util.spec_from_file_location(
            "rlaunch_controller",
            project_root / "verl" / "utils" / "rlaunch_controller.py"
        )
        rlaunch_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rlaunch_module)
        RlaunchController = rlaunch_module.RlaunchController
        
        # Mirrors steptron spawn_tasks() logic
        if "," in charged_group:
            # Multiple charged groups (mirrors steptron charged_group_dict）
            print("WARN: Multiple charged groups not supported yet, using first group")
            charged_group = charged_group.split(",")[0]
        
        # Build rlaunch command and execute (mirrors steptron logic)）
        print(f"\nMirrors steptron logic：")
        print(f"  steptron: RlaunchController(resource_cfg).run(command, charged_group)")
        print(f"  verl:     RlaunchController(resource_cfg).run(command, charged_group)\n")
        
        # Execute rlaunch (exact mirror of steptron）
        controller = RlaunchController(resource_cfg)
        worker = controller.run(
            command=command,
            charged_group=charged_group,
            image=None,  # No image, run code directly
            code_mount_point=None,
        )
        
        # Wait for task to complete
        print(f"\n✅ Rlaunch Task submitted (PID: {worker.pid})")
        print(f"Task will run on {resource_cfg.replica} machines, {resource_cfg.gpu} GPU")
        print(f"EXP_ID: {exp_id}")
        print(f"\nWait for task to complete... (Ctrl+C to stop)")
        
        try:
            worker.wait()
        except KeyboardInterrupt:
            print("\n\n🛑 Interrupt signal received, stopping task...")
            worker.terminate()
            worker.wait(timeout=10)
    
    def parse_args(self):
        """
        Parse CLI args
        
        Mirrors steptron exactly: RlaunchRun.parse_args()
        """
        example = (
            "Example:\n"
            "  # single-node training\n"
            "  python verl/tools/torchrun_launcher.py examples/sft/gsm8k/oprover_sft_config.py buffer\n"
            "\n"
            "  # multi-node training (replica=2)\n"
            "  python verl/tools/torchrun_launcher.py examples/sft/gsm8k/oprover_sft_config.py buffer \\\n"
            "    resource_cfg.replica=2\n"
            "\n"
            "  # Mirror steptron:\n"
            "  python tools/rlaunch_run.py playground/pretrain/qwen3_base_1127_32k.py buffer\n"
        )
        note = (
            "Note:\n"
            "  Any unrecognized extra arguments will be passed directly to the exp.\n"
            "  For example:\n"
            "    python verl/tools/torchrun_launcher.py config.py buffer trainer.lr=1e-4\n"
            "  will pass `trainer.lr=1e-4` to the config.\n"
            "\n"
            "  Mirrors steptron logic:\n"
            "  - steptron: python tools/rlaunch_run.py exp.py group [args...]\n"
            "  - verl:     python verl/tools/torchrun_launcher.py exp.py group [args...]\n"
        )
        epilog_text = example + '\n' + note
        
        parser = argparse.ArgumentParser(
            description="Run verl exp with rlaunch (Mirrors steptron exactly: rlaunch_run.py)",
            epilog=epilog_text,
            formatter_class=argparse.RawTextHelpFormatter
        )
        
        parser.add_argument(
            "exp",
            help="relative or absolute path to your exp config file"
        )
        
        parser.add_argument(
            "charged_group",
            nargs='?',  # Changed to optional param
            default=None,  # Default: None, read from config file
            help="the group name to charge (e.g., 'buffer', 'project'). If not provided, uses the value from config file."
        )
        
        args, extra_args = parser.parse_known_args()
        
        return args, extra_args


if __name__ == "__main__":
    launcher = TorchrunLauncher()
    launcher.run()
