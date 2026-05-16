#!/usr/bin/env python3
"""
Multi-Round Feedback Inference Script (Simplified)
Simplified multi-round feedback inference script - handles validation and inference logic only.

This script handles inference and validation logic only.
Server deployment is handled by the bash script.
"""

import os
import sys
import subprocess
import time
import json
import requests
import argparse
from pathlib import Path

class MultiRoundInference:
    def __init__(
        self,
        model_name,
        dataset_name,
        split_num,
        prompt_config,
        max_rounds,
        input_file=None,
        reconstruct_proof=True,
        model_path=None,
        continue_on_success=False,
        max_heartbeats=2000000,
    ):
        # Basic parameters
        self.model_name = model_name
        self.model_path = model_path
        self.dataset_name = dataset_name
        self.split_num = f"{int(split_num):02d}"  # used for file naming and identification
        self.prompt_config = prompt_config
        self.max_rounds = int(max_rounds)
        self.reconstruct_proof = reconstruct_proof
        self.continue_on_success = continue_on_success
        # Validation (Lean) config:
        # - 0 means unlimited in Lean
        # - -1 means "do not inject; use Lean default (200k)"
        self.max_heartbeats = int(max_heartbeats) if max_heartbeats is not None else 2000000

        # Path configuration
        repo_root = Path(os.environ.get("OPROVER_ROOT", Path(__file__).resolve().parents[2]))
        self.oprover_dir = Path(os.environ.get("OPROVER_INFERENCE_ROOT", Path(__file__).resolve().parent))
        output_root = Path(os.environ.get("OPROVER_OUTPUT_ROOT", repo_root / "outputs"))
        data_root = Path(os.environ.get("OPROVER_DATA_ROOT", repo_root / "data"))
        verifier_root = Path(os.environ.get("OPROVER_KIMINA_LEAN_SERVER_ROOT", repo_root / "components" / "kimina-lean-server"))
        self.data_root_dir = output_root / "generated_data"
        self.input_data_root_dir = data_root
        self.validation_service_dir = verifier_root / "server" / "proof"

        # Create required directories
        # Ensure we use the correct dataset name (not full path)
        if self.dataset_name.startswith('/'):
            # If dataset_name is a full path, extract the directory name
            dataset_dir_name = Path(self.dataset_name).name
        else:
            # If dataset_name is just a name, use it directly
            dataset_dir_name = self.dataset_name
        self.output_dir = self.data_root_dir / dataset_dir_name / f"{self.model_name}_results"
        self.validation_dir = self.output_dir
        self.log_dir = self.output_dir / "logs"

        for dir_path in [self.output_dir, self.log_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Validation service config
        self.validation_server_port = int(os.environ.get("OPROVER_LEAN_SERVER_PORT", "8002"))
        self.validation_script = self.validation_service_dir / "lean_proof_v2.py"
        
        # Inference config
        self.config_file = self.get_model_config()
        self.log_prefix = self.get_log_prefix()
        self.batch_size = "3000"

        # Initial input file path
        if input_file:
            self.initial_input_file = input_file
            print(f"Using provided input file: {self.initial_input_file}")
        else:
            self.initial_input_file = str(self.input_data_root_dir / self.dataset_name / f"lean_statement_part_{self.split_num}.jsonl")
            print(f"Using default input file: {self.initial_input_file}")

        # Check input file exists
        if not Path(self.initial_input_file).exists():
            raise FileNotFoundError(f"Input file not found: {self.initial_input_file}")

        print(f"✅ Input file exists and is accessible")
        print(f"Split number (for file naming): {self.split_num}")
    
    def get_model_config(self):
        """Return config file path based on model name"""
        config_map = {
            "DeepSeek-Prover-V2-7B": "config/config_dpsk.yaml",
            "Goedel-Prover-V2-8B": "config/config_goedel.yaml", 
            "Goedel-Prover-V2-32B": "config/config_goedel.yaml",
            "Kimina-Prover-72B": "config/config_kimina.yaml",
            "qwen3-base-sft": "config/config_qwen.yaml"
        }
        return config_map.get(self.model_name, "config/config_qwen.yaml")
    
    def get_log_prefix(self):
        """Return log prefix based on model name"""
        prefix_map = {
            "DeepSeek-Prover-V2-7B": "dpsk",
            "Goedel-Prover-V2-8B": "g8",
            "Goedel-Prover-V2-32B": "g32", 
            "Kimina-Prover-72B": "k72",
            "qwen3-base-sft": "q8"
        }
        if self.model_name in prefix_map:
            return prefix_map[self.model_name]
        else:
            import re
            simplified = re.sub(r'[^a-z0-9]', '', self.model_name.lower())
            return simplified[:10]
    
    def check_service_health(self):
        """Check if validation service is running"""
        try:
            response = requests.get(f"http://localhost:{self.validation_server_port}/health", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False
    
    def run_inference_round(self, round_num, input_file, round_output_dir):
        """Run a single inference round"""
        print(f"=== Round {round_num}: Starting inference ===")
        print(f"Input file: {input_file}")

        # Create output directory
        Path(round_output_dir).mkdir(parents=True, exist_ok=True)

        # Set output file path
        inference_output_file = self.output_dir / f"part_{self.split_num}_round{round_num}_inference.jsonl"

        # Always use the user-provided prompt_config
        # data_loader.py handles missing fields (fills in defaults)
        # This allows feedback data in first-round inputs to be used too
        actual_prompt_config = self.prompt_config
        print(f"📝 Round {round_num}: Using prompt config: {actual_prompt_config}")

        # Build inference command
        log_file = self.log_dir / f"{self.log_prefix}_{actual_prompt_config}_round{round_num}_worker_{self.split_num}.log"

        # Handle mode parameter
        mode = actual_prompt_config if actual_prompt_config.endswith('-bon') else f"{actual_prompt_config}-bon"

        cmd = [
            "python", "infer/infer.py",
            "--config", self.config_file,
            "--split", str(input_file),  # use the input_file argument
            "--mode", mode,
            "--model_name", self.model_name,
            "--output_dir", round_output_dir,
            "--output_file", str(inference_output_file),  # directly specify output file path
            "--batch_size", self.batch_size,
            "--use_accel",
            "--index", "0",
            "--world_size", "1"
        ]

        # If model_path is provided, add to command
        if self.model_path:
            cmd.extend(["--model_path", self.model_path])

        try:
            print(f"Running command: {' '.join(cmd)}")

            # Set environment variables
            env = os.environ.copy()
            env['PYTHONPATH'] = str(self.oprover_dir)
            # Pass the original input file path to data_loader via environment variable
            # This allows data_loader to look up RAG data from the original file
            # instead of requiring it to be merged into every round's input file
            env['ORIGINAL_DATA_FILE'] = str(self.initial_input_file)
            # Pass a per-run seed so that RAG selection is deterministic across rounds
            # but varies between different inference runs.
            if not hasattr(self, '_rag_run_seed'):
                import time
                self._rag_run_seed = str(int(time.time()) % 1000000)
            env['RAG_RUN_SEED'] = self._rag_run_seed
            if self.continue_on_success:
                env['CONTINUE_ON_SUCCESS'] = 'true'

            # Run inference
            with open(log_file, 'w') as f:
                process = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=self.oprover_dir)

            # Don't rely on return code; instead check if target file was generated
            # Now infer.py directly outputs to the expected path
            expected_output_file = self.output_dir / f"part_{self.split_num}_round{round_num}_inference.jsonl"
            
            if expected_output_file.exists():
                print(f"✅ Round {round_num} inference completed successfully (output file found)")
                return True
            else:
                print(f"❌ Round {round_num} inference failed (no output file generated)")
                print(f"Expected output file: {expected_output_file}")
                return False
                
        except Exception as e:
            print(f"❌ Error in round {round_num} inference: {e}")
            return False
    
    def run_validation(self, round_num, inference_output_file, validation_output_file):
        """Run validation"""
        print(f"=== Round {round_num}: Starting validation ===")

        # Check validation service health
        if not self.check_service_health():
            print("❌ Validation service is not running")
            return False
        
        try:
            log_file = self.log_dir / f"validation_round{round_num}_{self.split_num}.log"
            
            cmd = [
                "python", str(self.validation_script),
                "--input_file", str(inference_output_file),
                "--output_file", str(validation_output_file),
                "--reconstruct-proof", str(self.reconstruct_proof)
            ]
            # Pass maxHeartbeats injection to lean_proof_v2.py
            # -1 means "do not inject" (Lean default 200k)
            if self.max_heartbeats is not None and int(self.max_heartbeats) >= 0:
                cmd.extend(["--max-heartbeats", str(int(self.max_heartbeats))])
            
            print(f"Running validation command: {' '.join(cmd)}")
            
            # Set environment variables
            env = os.environ.copy()
            env['PYTHONPATH'] = str(self.validation_service_dir)
            
            with open(log_file, 'w') as f:
                process = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=self.validation_service_dir)
            
            if process.returncode == 0:
                # Validation script should directly output to the specified file path
                if Path(validation_output_file).exists():
                    print(f"✅ Round {round_num} validation completed successfully")
                    print(f"Validation results saved to: {validation_output_file}")
                else:
                    print(f"❌ Validation output file not found at: {validation_output_file}")
                    return False
            else:
                print(f"❌ Round {round_num} validation failed with return code: {process.returncode}")
            
            return process.returncode == 0
            
        except Exception as e:
            print(f"❌ Error in round {round_num} validation: {e}")
            return False
    
    def check_validation_results(self, validation_file, round_num):
        """Check validation results, return failure count"""
        print(f"=== Round {round_num} Validation Results ===")

        try:
            failed_count = 0
            success_count = 0
            total_count = 0

            with open(validation_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        total_count += 1
                        if data.get('success', False):
                            success_count += 1
                        else:
                            failed_count += 1
                    except json.JSONDecodeError:
                        continue

            # Calculate accuracy
            if total_count > 0:
                accuracy = (success_count / total_count) * 100
                print(f"📊 Round {round_num} Statistics:")
                print(f"   ✅ Successful: {success_count}")
                print(f"   ❌ Failed: {failed_count}")
                print(f"   📈 Total: {total_count}")
                print(f"   🎯 Accuracy: {accuracy:.2f}%")
            else:
                print(f"⚠️  No validation results found in round {round_num}")
            
            print("=" * 40)
            return failed_count
            
        except Exception as e:
            print(f"❌ Error checking validation results: {e}")
            return 0
    
    def is_valid_file(self, file_path):
        """Check if a file exists and is non-empty (has content)"""
        if not Path(file_path).exists():
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # Check if file has non-empty lines
                for line in f:
                    if line.strip():  # If a non-empty line is found
                        return True
                return False  # File exists but all lines are empty
        except Exception:
            return False

    def inference_has_usable_content(self, file_path):
        """Check if inference results contain content usable for validation.

        Criteria:
        - Only considered usable if there exists at least one non-empty response_n (at least one non-empty string in the list)
        """
        path_obj = Path(file_path)
        if not path_obj.exists():
            return False
        try:
            with open(path_obj, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    # Prefer response_n
                    resp_n = item.get('response_n', None)
                    if isinstance(resp_n, list) and any(isinstance(x, str) and x.strip() for x in resp_n):
                        return True
            return False
        except Exception:
            return False

    def inference_all_unusable(self, file_path):
        """Return True if file exists but all entries are unusable. False otherwise."""
        path_obj = Path(file_path)
        if not path_obj.exists():
            return False
        any_line = False
        try:
            with open(path_obj, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    any_line = True
                    try:
                        item = json.loads(line)
                    except Exception:
                        # Unparseable entries are unusable, continue
                        continue
                    resp_n = item.get('response_n', None)
                    if isinstance(resp_n, list) and any(isinstance(x, str) and x.strip() for x in resp_n):
                        return False
            # If there are lines but no usable content found, all is unusable
            return any_line
        except Exception:
            return False
    
    def check_existing_rounds(self):
        """Check for existing round results to support resume"""
        print("🔍 Checking for existing results to enable resume functionality...")

        existing_rounds = []
        start_round = 1

        for i in range(1, self.max_rounds + 1):
            inference_output_file = self.output_dir / f"part_{self.split_num}_round{i}_inference.jsonl"
            validation_output_file = self.validation_dir / f"part_{self.split_num}_round{i}_proof.jsonl"

            # Inference file must exist, be non-empty, AND contain valid content for validation
            inference_valid = self.is_valid_file(inference_output_file) and self.inference_has_usable_content(inference_output_file)
            validation_valid = self.is_valid_file(validation_output_file)

            # If validation file exists, this round is complete (validation needs inference, so inference must have been done)
            # Even if inference file is now unusable, the round should still be considered done
            if validation_valid:
                existing_rounds.append(i)
                start_round = i + 1
                if inference_valid:
                    print(f"  ✅ Round {i}: Both inference and validation files exist with content")
                else:
                    print(f"  ✅ Round {i}: Validation file exists (round completed, inference file may have been cleaned)")
            elif inference_valid and not validation_valid:
                print(f"  ⚠️  Round {i}: Only inference file exists with content, validation incomplete")
                # If only inference file exists, restart validation from this round
                start_round = i
                break
            else:
                print(f"  ❌ Round {i}: No valid files exist")
                break
        
        if existing_rounds:
            print(f"📊 Found {len(existing_rounds)} completed rounds: {existing_rounds}")
            if start_round > self.max_rounds:
                print(f"✅ All rounds ({self.max_rounds}) are already completed!")
            else:
                print(f"🔄 Resuming from round {start_round}")
        else:
            print("🆕 Starting fresh from round 1")

        return start_round

    def show_status_summary(self):
        """Display current pipeline status summary"""
        print("📋 PIPELINE STATUS SUMMARY")
        print("-" * 40)

        total_rounds = self.max_rounds
        completed_rounds = 0
        incomplete_rounds = []

        for i in range(1, total_rounds + 1):
            inference_file = self.output_dir / f"part_{self.split_num}_round{i}_inference.jsonl"
            validation_file = self.validation_dir / f"part_{self.split_num}_round{i}_proof.jsonl"

            if self.is_valid_file(inference_file) and self.is_valid_file(validation_file):
                completed_rounds += 1
            else:
                incomplete_rounds.append(i)

        print(f"📊 Total rounds: {total_rounds}")
        print(f"✅ Completed rounds: {completed_rounds}")
        print(f"⏳ Incomplete rounds: {len(incomplete_rounds)}")

        if completed_rounds > 0:
            progress = (completed_rounds / total_rounds) * 100
            print(f"📈 Progress: {progress:.1f}%")

        if incomplete_rounds:
            print(f"🔄 Next round to process: {min(incomplete_rounds)}")

        print("-" * 40)

    def run(self):
        """Run the main multi-round inference loop"""
        print("Starting multi-round inference process...")
        print(f"Model: {self.model_name}, Dataset: {self.dataset_name}, Split: {self.split_num}")
        print(f"Input File: {self.initial_input_file}")
        print(f"Max Rounds: {self.max_rounds}")
        print("=" * 50)
        
        # Display current status summary
        self.show_status_summary()

        # Check for existing round results to support resume
        start_round = self.check_existing_rounds()

        # If all rounds are complete, exit directly
        if start_round > self.max_rounds:
            print()
            print("/" * 50)
            print("/// ALL ROUNDS ALREADY COMPLETED")
            print("/" * 50)
            print("✅ All rounds have been completed. No work needed.")
            print(f"📁 Results are available in: {self.output_dir}")
            print("=" * 50)
            return True

        current_input_file = self.initial_input_file

        if start_round > 1:
            print(f"🔄 Found existing results from round {start_round - 1}, continuing from round {start_round}")
            # Set current input file to the previous round's validation result
            prev_validation_file = self.validation_dir / f"part_{self.split_num}_round{start_round - 1}_proof.jsonl"

            if prev_validation_file.exists():
                current_input_file = str(prev_validation_file)
                print(f"📁 Using previous validation result as input: {current_input_file}")

        for round_num in range(start_round, self.max_rounds + 1):
            print()
            print("/" * 50)
            print(f"/// ROUND {round_num} / {self.max_rounds}")
            print("/" * 50)
            # Set current round's output file paths
            inference_output_file = self.output_dir / f"part_{self.split_num}_round{round_num}_inference.jsonl"
            validation_output_file = self.validation_dir / f"part_{self.split_num}_round{round_num}_proof.jsonl"

            # If validation file already exists, this round is complete - skip entirely
            if self.is_valid_file(validation_output_file):
                print(f"✅ Round {round_num} already completed (validation file exists)")
                print(f"⏭️  Skipping round {round_num} entirely")
                # Update input file to current round's validation result for next round
                current_input_file = str(validation_output_file)
                # Check validation results
                failed_count = self.check_validation_results(str(validation_output_file), round_num)
                # If not the last round, check if we should continue
                if round_num < self.max_rounds:
                    if failed_count == 0 and not self.continue_on_success:
                        print("🎉 All problems solved successfully! No need for further rounds.")
                        break
                    elif failed_count == 0:
                         print("🎉 All problems solved, but continuing as continue_on_success is enabled.")
                    print(f"➡️  Next round will use validation result as input: {current_input_file}")
                continue

            # Check if inference output file already exists and has content
            if self.is_valid_file(inference_output_file) and self.inference_has_usable_content(inference_output_file):
                print(f"📁 Round {round_num} inference output already exists with content: {inference_output_file.name}")
                print(f"⏭️  Skipping inference for round {round_num}")
            else:
                # Step 1: Run inference
                print(f"Starting round {round_num} inference...")
                # If file exists and all entries are unusable, delete it to force clean re-run
                try:
                    if self.inference_all_unusable(inference_output_file):
                        print(f"🧹 Detected inference file with all unusable entries. Deleting: {inference_output_file}")
                        Path(inference_output_file).unlink(missing_ok=True)
                except Exception as e:
                    print(f"⚠️  Failed to clean unusable inference file: {e}")

                try:
                    self.run_inference_round(round_num, current_input_file, str(self.output_dir))
                except Exception as e:
                    print(f"⚠️  Round {round_num} inference encountered an error: {e}")
                    print(f"⏭️  Continuing to check if output file was generated...")

                # Check if inference script generated the output file
                if not inference_output_file.exists():
                    print(f"❌ Round {round_num} failed: No inference output file generated")
                    print(f"Expected file: {inference_output_file}")
                    print(f"⏭️  Skipping round {round_num} and continuing...")
                    return False

                print(f"✅ Round {round_num} inference result saved: {inference_output_file.name}")

            # Check if validation output file already exists and has content
            if self.is_valid_file(validation_output_file):
                print(f"📁 Round {round_num} validation output already exists with content: {validation_output_file.name}")
                print(f"⏭️  Skipping validation for round {round_num}")
            else:
                # Step 2: Run validation
                if not self.run_validation(round_num, str(inference_output_file), str(validation_output_file)):
                    print(f"❌ Round {round_num} validation failed. Stopping.")
                    return False

                # Check if validation output file exists
                if not validation_output_file.exists():
                    print(f"❌ Validation output file not found: {validation_output_file}")
                    return False

            # Step 3: Check validation results
            failed_count = self.check_validation_results(str(validation_output_file), round_num)
            
            # If not the last round, check if we should continue
            if round_num < self.max_rounds:
                if failed_count == 0 and not self.continue_on_success:
                    print("🎉 All problems solved successfully! No need for further rounds.")
                    break
                elif failed_count == 0:
                     print("🎉 All problems solved, but continuing as continue_on_success is enabled.")

                # Use validation result directly as next round's input
                # data_loader.py reads RAG data via ORIGINAL_DATA_FILE env var
                current_input_file = str(validation_output_file)
                print(f"➡️  Next round will use validation result as input: {current_input_file}")
            else:
                # Last round - also update current_input_file for possible future extensions
                current_input_file = str(validation_output_file)

        print()
        print("/" * 50)
        print("/// MULTI-ROUND PROCESS COMPLETED")
        print("/" * 50)

        # Final summary stats
        print("📊 FINAL RESULTS SUMMARY")
        print("=" * 50)

        all_rounds_stats = []
        for round_num in range(1, self.max_rounds + 1):
            validation_file = self.validation_dir / f"part_{self.split_num}_round{round_num}_proof.jsonl"
            if self.is_valid_file(validation_file):
                try:
                    success_count = 0
                    failed_count = 0
                    total_count = 0
                    with open(validation_file, 'r') as f:
                        for line in f:
                            try:
                                data = json.loads(line.strip())
                                total_count += 1
                                if data.get('success', False):
                                    success_count += 1
                                else:
                                    failed_count += 1
                            except json.JSONDecodeError:
                                continue

                    if total_count > 0:
                        accuracy = (success_count / total_count) * 100
                        all_rounds_stats.append((round_num, success_count, failed_count, total_count, accuracy))
                        print(f"Round {round_num}: {success_count}/{total_count} successful ({accuracy:.1f}%)")
                    else:
                        print(f"Round {round_num}: No results")
                except Exception as e:
                    print(f"Round {round_num}: Error reading results - {e}")

        print("=" * 50)

        print()
        print(f"All output files (inference + validation) saved in: {self.output_dir}")
        print(f"All logs saved in: {self.log_dir}")
        print("✅ Multi-round feedback process completed successfully!")

        return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Multi-Round Feedback Inference Script')
    parser.add_argument('--model_name', type=str, default='DeepSeek-Prover-V2-7B', help='Model name (for identification and logging)')
    parser.add_argument('--model_path', type=str, default=None, help='Optional: absolute path to model (overrides config path)')
    parser.add_argument('--dataset_name', type=str, default='FineLeanCorpus', help='Dataset name')
    parser.add_argument('--split_num', type=str, default='00', help='Split number')
    parser.add_argument('--prompt_config', type=str, default='proof_cot_feedback', help='Prompt configuration')
    parser.add_argument('--max_rounds', type=str, default='3', help='Maximum number of rounds')
    parser.add_argument('--input_file', type=str, help='Path to the input JSONL file (optional)')
    parser.add_argument('--reconstruct_proof', type=str, default='True', help='Whether to reconstruct proof')
    parser.add_argument('--continue_on_success', type=str, default='false', help='Continue inference even if successful')
    parser.add_argument(
        '--max_heartbeats',
        type=int,
        default=2000000,
        help='Max Heartbeats for Lean verification. 0 means unlimited. -1 disables injection (uses Lean default 200k). Default: 2000000.',
    )
    
    args = parser.parse_args()
    
    try:
        runner = MultiRoundInference(
            args.model_name, 
            args.dataset_name, 
            args.split_num, 
            args.prompt_config, 
            args.max_rounds,
            args.input_file,
            args.reconstruct_proof,
            args.model_path,
            continue_on_success=(args.continue_on_success.lower() == 'true'),
            max_heartbeats=args.max_heartbeats,
        )
        success = runner.run()
        return 0 if success else 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 1
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())