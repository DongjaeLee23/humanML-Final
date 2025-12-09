"""
Run All Script - Complete Pipeline
Executes data generation, training, and evaluation in sequence
"""

import os
import subprocess
import sys

def run_command(command, description):
    """
    Run a command and handle errors.
    """
    print("\n" + "="*70)
    print(f"STEP: {description}")
    print("="*70)
    print(f"Running: {command}\n")
    
    result = subprocess.run(command, shell=True)
    
    if result.returncode != 0:
        print(f"\n ERROR: {description} failed!")
        print("Please check the error messages above and fix before continuing.")
        sys.exit(1)
    else:
        print(f"\n SUCCESS: {description} completed!")
    
    return result.returncode

def main():
    """
    Run complete project pipeline.
    """
    print("\n" + "="*70)
    print("CONTEXT-DEPENDENT LEARNING PROJECT")
    print("Complete Pipeline Execution")
    print("="*70)
    print("\nThis will:")
    print("  1. Generate datasets")
    print("  2. Test model architectures")
    print("  3. Train all three models")
    print("  4. Evaluate and create visualizations")
    print("\nEstimated time: 15-20 minutes")
    print("="*70)
    
    # response = input("\nReady to start? (y/n): ")
    # if response.lower() != 'y':
    #     print("Exiting...")
    #     return
    
    # Step 1: Generate data
    run_command(
        "python data_generation.py",
        "Generating synthetic datasets"
    )
    
    # Step 2: Test models
    run_command(
        "python models.py",
        "Testing model architectures"
    )
    
    # Step 3: Train models
    run_command(
        "python train.py",
        "Training all three models (this may take 10-15 minutes)"
    )
    
    # Step 4: Evaluate models
    run_command(
        "python evaluate.py",
        "Evaluating models and generating visualizations"
    )
    
    # Final summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  data/           - Training and test datasets")
    print("  checkpoints/    - Trained model weights")
    print("  results/        - Evaluation results and plots")
    print("\nNext steps:")
    print("  1. Review plots in results/ directory")
    print("  2. Check evaluation_summary.json for numerical results")
    print("  3. Compare with human benchmarks in human_data_benchmarks.py")
    print("  4. Start writing your paper!")
    print("\nKey files to check:")
    print("  • results/model_comparison_accuracy.png")
    print("  • results/model_comparison_switching.png")
    print("  • results/evaluation_summary.json")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
