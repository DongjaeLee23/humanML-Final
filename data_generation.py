"""
Data Generation for Context-Dependent Learning Project
Includes: label noise, adversarial tests, generalization tests, rapid switching
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

SHAPES = [0, 1, 2, 3, 4]
COLORS = [0, 1, 2, 3, 4]
SIZES = [0, 1, 2]
H_POS = [0, 1, 2]
V_POS = [0, 1, 2]
SHAPE_NAMES = {
    0: "circle",
    1: "square",
    2: "triangle",
    3: "star",
    4: "diamond",
}

COLOR_NAMES = {
    0: "red",
    1: "blue",
    2: "green",
    3: "yellow",
    4: "purple",
}


def generate_context_dataset(
    n_samples=2000,
    contexts='all', 
    label_noise=0.15,
    feature_correlation=0.3,
    held_out_combinations=None,
    seed=42
):
    """
    Generate colored shapes with context-dependent classification rules.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate per context
    contexts : str or list
        'all' or list of context IDs [0, 1, 2, 3]
    label_noise : float
        Probability of flipping label to wrong value (0.15 = 15% noise)
    feature_correlation : float
        Probability of sampling correlated features (e.g., red circles more common)
    held_out_combinations : list of tuples
        Feature combinations to exclude, e.g., [(shape=0, color=0), ...]
    seed : int
        Random seed for reproducibility
        
    Returns:
    --------
    dict with keys:
        - 'shape': array of shape IDs
        - 'color': array of color IDs
        - 'size': array of size IDs
        - 'location_h': array of horizontal position IDs
        - 'location_v': array of vertical position IDs
        - 'context': array of context IDs
        - 'label': array of classification labels
        - 'is_noisy': boolean array indicating noisy labels
    """
    np.random.seed(seed)
    
    data = {
        'shape': [],
        'color': [],
        'size': [],
        'location_h': [],
        'location_v': [],
        'context': [],
        'label': [],
        'is_noisy': [],
        'stimulus_name': []
    }
    
    if contexts == 'all':
        context_list = [0, 1, 2, 3]
    else:
        context_list = contexts if isinstance(contexts, list) else [contexts]
    
    # Define some correlated feature pairs (makes task more realistic)
    # E.g., red circles and blue squares are more common
    correlated_pairs = [
        (0, 0),  # red circle
        (1, 1),  # blue square
        (2, 2),  # green triangle
    ]
    
    if held_out_combinations is None:
        held_out_combinations = []
    
    # Generate balanced samples for each context
    for context in context_list:
        samples_generated = 0
        attempts = 0
        max_attempts = n_samples * 10  # Prevent infinite loop
        
        while samples_generated < n_samples and attempts < max_attempts:
            attempts += 1
            
            # Sample features with optional correlation
            if np.random.random() < feature_correlation and len(correlated_pairs) > 0:
                # Sample a correlated pair
                shape, color = correlated_pairs[np.random.randint(0, len(correlated_pairs))]
            else:
                # Sample independently
                shape = np.random.choice(SHAPES)
                color = np.random.choice(COLORS)
            
            size = np.random.choice(SIZES)
            loc_h = np.random.choice(H_POS)
            loc_v = np.random.choice(V_POS)
            
            # Skip held-out combinations (for generalization test)
            if (shape, color) in held_out_combinations:
                continue
            
            # Determine correct label based on context
            if context == 0:  # Color context (5-way)
                correct_label = color
            elif context == 1:  # Shape context (5-way)
                correct_label = shape
            elif context == 2:  # Size context (3-way)
                correct_label = size
            elif context == 3:  # Location context (9-way)
                correct_label = loc_v * 3 + loc_h
            else:
                raise ValueError(f"Unknown context: {context}")
            
            # Add label noise (flip to wrong label with probability label_noise)
            is_noisy = np.random.random() < label_noise
            if is_noisy:
                # Flip to a different label (not the correct one)
                if context == 0 or context == 1:
                    possible_labels = [i for i in range(5) if i != correct_label]
                elif context == 2:
                    possible_labels = [i for i in range(3) if i != correct_label]
                else:  # context == 3
                    possible_labels = [i for i in range(9) if i != correct_label]
                label = np.random.choice(possible_labels)
            else:
                label = correct_label
            
            # Create stimulus name for interpretability
            shape_name = SHAPE_NAMES[shape]
            color_name = COLOR_NAMES[color]
            size_name = ['small', 'medium', 'large'][size]
            loc_h_name = ['left', 'center', 'right'][loc_h]
            loc_v_name = ['top', 'middle', 'bottom'][loc_v]
            stimulus_name = f"{color_name}_{shape_name}_{size_name}_{loc_v_name}_{loc_h_name}"
            
            data['shape'].append(shape)
            data['color'].append(color)
            data['size'].append(size)
            data['location_h'].append(loc_h)
            data['location_v'].append(loc_v)
            data['context'].append(context)
            data['label'].append(label)
            data['is_noisy'].append(is_noisy)
            data['stimulus_name'].append(stimulus_name)
            
            samples_generated += 1
    
    # Convert to numpy arrays
    for key in data:
        if key not in ['is_noisy', 'stimulus_name']:
            data[key] = np.array(data[key], dtype=np.float32)
        elif key == 'is_noisy':
            data[key] = np.array(data[key], dtype=bool)
        else:
            data[key] = np.array(data[key])
    
    return data


def generate_switching_test_data(
    n_trials=800, 
    contexts=[0, 1, 2, 3], 
    switch_condition='high',
    label_noise=0.0,
    seed=42
):
    """
    Generate test data with controlled context switching patterns.
    
    Parameters:
    -----------
    n_trials : int
        Total number of test trials
    contexts : list
        List of context IDs to use
    switch_condition : str
        'blocked': AAAA...BBBB (no switches, easiest)
        'low': AAA B AAA B... (occasional switches)
        'high': ABABAB... (frequent switches)
        'rapid': Switch every 1-2 trials (hardest)
        'surprise': Long stable periods with unexpected switches
    label_noise : float
        Probability of label noise (usually 0 for test)
    seed : int
        Random seed
        
    Returns:
    --------
    dict with test data and switch indicators
    """
    np.random.seed(seed)
    
    data = {
        'shape': [],
        'color': [],
        'size': [],
        'location_h': [],
        'location_v': [],
        'context': [],
        'label': [],
        'trial_num': [],
        'is_switch': [],
        'switch_type': [],  # 'none', 'expected', or 'surprise'
        'stimulus_name': []
    }
    
    # Generate context sequence based on switch condition
    if switch_condition == 'blocked':
        # Equal blocks for each context (no switches within blocks)
        trials_per_context = n_trials // len(contexts)
        context_sequence = []
        for ctx in contexts:
            context_sequence.extend([ctx] * trials_per_context)
        while len(context_sequence) < n_trials:
            context_sequence.append(contexts[0])
    
    elif switch_condition == 'low':
        # Switch every 10 trials
        context_sequence = []
        ctx_idx = 0
        for i in range(n_trials):
            if i % 10 == 0 and i > 0:
                ctx_idx = (ctx_idx + 1) % len(contexts)
            context_sequence.append(contexts[ctx_idx])
    
    elif switch_condition == 'high':
        # Alternate every trial
        context_sequence = [contexts[i % len(contexts)] for i in range(n_trials)]
    
    elif switch_condition == 'rapid':
        # Switch every 1-2 trials
        context_sequence = []
        ctx_idx = 0
        i = 0
        while i < n_trials:
            # Stay for 1-2 trials
            stay_duration = np.random.randint(1, 3)
            for _ in range(stay_duration):
                if i < n_trials:
                    context_sequence.append(contexts[ctx_idx])
                    i += 1
            ctx_idx = (ctx_idx + 1) % len(contexts)
    
    elif switch_condition == 'surprise':
        # Long stable periods with unexpected switches
        context_sequence = []
        # Phase 1: Stable context 0 (200 trials)
        context_sequence.extend([contexts[0]] * 200)
        # Phase 2: Surprise switch to context 1 (200 trials)
        context_sequence.extend([contexts[1]] * 200)
        # Phase 3: Rapid switching (200 trials)
        for i in range(200):
            context_sequence.append(contexts[i % len(contexts)])
        # Phase 4: Another surprise switch (200 trials)
        context_sequence.extend([contexts[2 % len(contexts)]] * 200)

        context_sequence = context_sequence[:n_trials]
        while len(context_sequence) < n_trials:
            context_sequence.append(contexts[0])
    
    else:
        raise ValueError("switch_condition must be 'blocked', 'low', 'high', 'rapid', or 'surprise'")
    
    # Generate stimuli for each trial
    for trial_num, context in enumerate(context_sequence):
        shape = np.random.choice(SHAPES)
        color = np.random.choice(COLORS)
        size = np.random.choice(SIZES)
        loc_h = np.random.choice(H_POS)
        loc_v = np.random.choice(V_POS)
        
        # Determine correct label
        if context == 0:
            correct_label = color
        elif context == 1:
            correct_label = shape
        elif context == 2:
            correct_label = size
        elif context == 3:
            correct_label = loc_v * 3 + loc_h
        else:
            correct_label = 0
        
        # Add optional label noise
        is_noisy = np.random.random() < label_noise
        if is_noisy:
            if context == 0 or context == 1:
                possible_labels = [i for i in range(5) if i != correct_label]
            elif context == 2:
                possible_labels = [i for i in range(3) if i != correct_label]
            else:
                possible_labels = [i for i in range(9) if i != correct_label]
            label = np.random.choice(possible_labels)
        else:
            label = correct_label
        
        # Determine if this is a switch trial
        is_switch = 0
        switch_type = 'none'
        if trial_num > 0 and context_sequence[trial_num] != context_sequence[trial_num - 1]:
            is_switch = 1
            # Determine if it's a surprise switch (after stable period)
            lookback = 5
            start = max(0, trial_num - lookback)
            was_stable = len(set(context_sequence[start:trial_num])) == 1
            switch_type = 'surprise' if was_stable else 'expected'
        
        shape_name = SHAPE_NAMES[shape]
        color_name = COLOR_NAMES[color]
        size_name = ['small', 'medium', 'large'][size]
        loc_h_name = ['left', 'center', 'right'][loc_h]
        loc_v_name = ['top', 'middle', 'bottom'][loc_v]
        stimulus_name = f"{color_name}_{shape_name}_{size_name}_{loc_v_name}_{loc_h_name}"
        
        data['shape'].append(shape)
        data['color'].append(color)
        data['size'].append(size)
        data['location_h'].append(loc_h)
        data['location_v'].append(loc_v)
        data['context'].append(context)
        data['label'].append(label)
        data['trial_num'].append(trial_num)
        data['is_switch'].append(is_switch)
        data['switch_type'].append(switch_type)
        data['stimulus_name'].append(stimulus_name)
    
    # Convert to numpy arrays
    for key in data:
        if key not in ['stimulus_name', 'switch_type']:
            data[key] = np.array(data[key], dtype=np.float32)
        else:
            data[key] = np.array(data[key])
    
    return data


def generate_generalization_test(n_samples=500, held_out_combinations=None, seed=42):
    """
    Test generalization to novel feature combinations.
    
    This tests if models learned true context-dependent rules or just
    memorized specific feature combinations.
    
    Example: Training never shows (red circle), but test includes it.
    Model must generalize to classify it correctly.
    
    Parameters:
    -----------
    n_samples : int
        Number of test samples
    held_out_combinations : list of tuples
        Feature combinations that were excluded from training
        E.g., [(0, 0), (1, 1)] for (red, circle) and (blue, square)
    seed : int
        Random seed
    """
    np.random.seed(seed)
    
    if held_out_combinations is None:
        # Default: hold out some common combinations
        held_out_combinations = [
            (0, 0),  # red circle
            (1, 1),  # blue square
            (2, 2),  # green triangle
        ]
    
    data = {
        'shape': [],
        'color': [],
        'size': [],
        'location_h': [],
        'location_v': [],
        'context': [],
        'label': [],
        'is_novel': [],
        'stimulus_name': []
    }
    
    for _ in range(n_samples):
        # Sample ONLY from held-out combinations
        shape, color = held_out_combinations[np.random.randint(0, len(held_out_combinations))]
        size = np.random.choice(SIZES)
        loc_h = np.random.choice(H_POS)
        loc_v = np.random.choice(V_POS)
        context = np.random.choice([0, 1, 2, 3])
        
        # Label based on context
        if context == 0:
            label = color
        elif context == 1:
            label = shape
        elif context == 2:
            label = size
        else:
            label = loc_v * 3 + loc_h
        
        shape_name = SHAPE_NAMES[shape]
        color_name = COLOR_NAMES[color]
        size_name = ['small', 'medium', 'large'][size]
        loc_h_name = ['left', 'center', 'right'][loc_h]
        loc_v_name = ['top', 'middle', 'bottom'][loc_v]
        stimulus_name = f"{color_name}_{shape_name}_{size_name}_{loc_v_name}_{loc_h_name}"
        
        data['shape'].append(shape)
        data['color'].append(color)
        data['size'].append(size)
        data['location_h'].append(loc_h)
        data['location_v'].append(loc_v)
        data['context'].append(context)
        data['label'].append(label)
        data['is_novel'].append(True)
        data['stimulus_name'].append(stimulus_name)
    
    for key in data:
        if key not in ['is_novel', 'stimulus_name']:
            data[key] = np.array(data[key], dtype=np.float32)
        elif key == 'is_novel':
            data[key] = np.array(data[key], dtype=bool)
        else:
            data[key] = np.array(data[key])
    
    return data


def generate_adversarial_test(n_samples=500, seed=42):
    """
    Adversarial test where irrelevant features are maximally misleading.
    
    Example in color context:
    - Relevant: color (determines label)
    - Irrelevant: shape
    - Adversarial: If color=red (label=0), set shape=1 (would be wrong in shape context)
    
    This tests if models truly learned which features matter in each context.
    
    Parameters:
    -----------
    n_samples : int
        Number of adversarial test samples
    seed : int
        Random seed
    """
    np.random.seed(seed)
    
    data = {
        'shape': [],
        'color': [],
        'size': [],
        'location_h': [],
        'location_v': [],
        'context': [],
        'label': [],
        'is_adversarial': [],
        'stimulus_name': []
    }
    
    contexts = [0, 1, 2, 3]
    
    for context in contexts:
        for _ in range(n_samples // 4):
            # Sample base features
            shape = np.random.choice(SHAPES)
            color = np.random.choice(COLORS)
            size = np.random.choice(SIZES)
            loc_h = np.random.choice(H_POS)
            loc_v = np.random.choice(V_POS)
            
            # Make irrelevant features misleading
            if context == 0:  # Color context
                label = color
                # Make shape misleading: if color=0, set shape=1
                shape = (color + 1) % 5
            elif context == 1:  # Shape context
                label = shape
                # Make color misleading
                color = (shape + 1) % 5
            elif context == 2:  # Size context
                label = size
                # Make shape and color misleading
                shape = (size + 1) % 5
                color = (size + 2) % 5
            else:  # Location context
                label = loc_v * 3 + loc_h
                # Make other features misleading
                shape = (label + 1) % 5
                color = (label + 2) % 5
            
            shape_name = SHAPE_NAMES[shape]
            color_name = COLOR_NAMES[color]
            size_name = ['small', 'medium', 'large'][size]
            loc_h_name = ['left', 'center', 'right'][loc_h]
            loc_v_name = ['top', 'middle', 'bottom'][loc_v]
            stimulus_name = f"{color_name}_{shape_name}_{size_name}_{loc_v_name}_{loc_h_name}"
            
            data['shape'].append(shape)
            data['color'].append(color)
            data['size'].append(size)
            data['location_h'].append(loc_h)
            data['location_v'].append(loc_v)
            data['context'].append(context)
            data['label'].append(label)
            data['is_adversarial'].append(True)
            data['stimulus_name'].append(stimulus_name)
    
    for key in data:
        if key not in ['is_adversarial', 'stimulus_name']:
            data[key] = np.array(data[key], dtype=np.float32)
        elif key == 'is_adversarial':
            data[key] = np.array(data[key], dtype=bool)
        else:
            data[key] = np.array(data[key])
    
    return data


def visualize_dataset(data, save_path='dataset_visualization.png'):
    """
    Visualize the generated dataset.
    """
    contexts = np.unique(data['context'])
    num_contexts = len(contexts)
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    
    # Plot 1: Distribution of stimuli by context
    context_counts = [np.sum(data["context"] == c) for c in contexts]
    axes[0, 0].bar(contexts, context_counts, alpha=0.8)
    axes[0, 0].set_title("Number of Samples per Context")
    axes[0, 0].set_xlabel("Context ID")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Add noise indicator if available
    if 'is_noisy' in data:
        noisy_pct = 100 * data['is_noisy'].sum() / len(data['is_noisy'])
        axes[0, 0].text(0.02, 0.98, f'Label Noise: {noisy_pct:.1f}%',
                       transform=axes[0, 0].transAxes,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       verticalalignment='top')
    
    # Plot 2: Label distribution by context
    for c in contexts:
        mask = data["context"] == c
        labels, counts = np.unique(data["label"][mask], return_counts=True)
        axes[0, 1].bar(labels + (0.1 * c), counts, width=0.1, label=f"Context {int(c)}")
    axes[0, 1].set_title("Label Distribution per Context")
    axes[0, 1].set_xlabel("Label")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # Plot 3: Feature distribution (shape)
    axes[1, 0].hist(data["shape"], bins=np.arange(7)-0.5, alpha=0.8)
    axes[1, 0].set_title("Shape Distribution")
    axes[1, 0].set_xlabel("Shape ID")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Plot 4: Feature distribution (color)
    axes[1, 1].hist(data["color"], bins=np.arange(7)-0.5, alpha=0.8)
    axes[1, 1].set_title("Color Distribution")
    axes[1, 1].set_xlabel("Color ID")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Plot 5: Feature: Size distribution (0–2)
    axes[2, 0].hist(data["size"], bins=np.arange(5)-0.5, alpha=0.8)
    axes[2, 0].set_title("Size Distribution")
    axes[2, 0].set_xlabel("Size ID")
    axes[2, 0].set_ylabel("Count")
    axes[2, 0].grid(axis='y', alpha=0.3)
    
    # Plot 6: Feature: Location distribution (H/V)
    axes[2, 1].hist([data["location_h"], data["location_v"]],
                    bins=np.arange(6)-0.5,
                    label=["Horizontal (0=left,1=center,2=right)",
                           "Vertical (0=top,1=center,2=bottom)"],
                    alpha=0.7)
    axes[2, 1].set_title("Location Feature Distribution")
    axes[2, 1].set_xlabel("Position ID")
    axes[2, 1].set_ylabel("Count")
    axes[2, 1].legend()
    axes[2, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=330, bbox_inches='tight')
    print(f"Dataset visualization saved to {save_path}")
    plt.close()


def save_dataset(data, filename='context_dataset.npz'):
    """
    Save dataset to disk.
    """
    np.savez(filename, **data)
    print(f"Dataset saved to {filename}")


def load_dataset(filename='context_dataset.npz'):
    """
    Load dataset from disk.
    """
    loaded = np.load(filename, allow_pickle=True)
    data = {key: loaded[key] for key in loaded.files}
    print(f"Dataset loaded from {filename}")
    return data


def print_dataset_stats(data):
    """
    Print statistics about the dataset.
    """
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total samples: {len(data['shape'])}")
    print(f"Contexts: {np.unique(data['context'])}")
    
    if 'is_noisy' in data:
        noisy_count = data['is_noisy'].sum()
        noisy_pct = 100 * noisy_count / len(data['is_noisy'])
        print(f"Label noise: {noisy_count} samples ({noisy_pct:.1f}%)")
    
    for context in np.unique(data['context']):
        mask = data['context'] == context
        context_names = {0: 'Color', 1: 'Shape', 2: 'Size', 3: 'Location'}
        context_name = context_names.get(int(context), 'Unknown')
        print(f"\n{context_name} Context (Context {int(context)}):")
        print(f"  Samples: {np.sum(mask)}")
        labels, counts = np.unique(data['label'][mask], return_counts=True)
        print(f"  Label distribution: {dict(zip(labels.astype(int), counts))}")
    
    print(f"\nFeature ranges:")
    print(f"  Shape: [{int(data['shape'].min())}, {int(data['shape'].max())}]")
    print(f"  Color: [{int(data['color'].min())}, {int(data['color'].max())}]")
    print(f"  Size: [{int(data['size'].min())}, {int(data['size'].max())}]")
    print(f"  Location H: [{int(data['location_h'].min())}, {int(data['location_h'].max())}]")
    print(f"  Location V: [{int(data['location_v'].min())}, {int(data['location_v'].max())}]")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("Generating Context-Dependent Learning Dataset...")
    print("="*60)
    
    # Create output directory
    os.makedirs('data', exist_ok=True)
    
    # Define held-out combinations for generalization test
    held_out_combos = [
        (0, 0),  # red circle
        (1, 1),  # blue square
        (2, 2),  # green triangle
    ]
    
    # ===================================================================
    # 1. TRAINING DATA (with noise and held-out combinations)
    # ===================================================================
    print("\n[1/7] Generating training data ...")
    train_data = generate_context_dataset(
        n_samples=2000,
        contexts='all',
        label_noise=0.15,
        feature_correlation=0.3,
        held_out_combinations=held_out_combos,  # Exclude these for generalization test
        seed=42
    )
    print_dataset_stats(train_data)
    save_dataset(train_data, 'data/train_data.npz')
    visualize_dataset(train_data, 'data/train_data_visualization.png')
    
    # ===================================================================
    # 2. VALIDATION DATA (clean, no noise)
    # ===================================================================
    print("\n[2/7] Generating validation data (CLEAN, no noise)...")
    val_data = generate_context_dataset(
        n_samples=400,  # Smaller validation set
        contexts='all',
        label_noise=0.0,  # No noise in validation
        feature_correlation=0.3,
        held_out_combinations=held_out_combos,
        seed=789
    )
    save_dataset(val_data, 'data/val_data.npz')
    
    # ===================================================================
    # 3. STANDARD TEST DATA (clean, no noise)
    # ===================================================================
    print("\n[3/7] Generating standard test data (CLEAN)...")
    test_data = generate_context_dataset(
        n_samples=400,
        contexts='all',
        label_noise=0.0,
        feature_correlation=0.3,
        held_out_combinations=held_out_combos,
        seed=123
    )
    save_dataset(test_data, 'data/test_data.npz')
    
    # ===================================================================
    # 4. SWITCHING TEST DATA (standard conditions)
    # ===================================================================
    print("\n[4/7] Generating switching test data...")
    for condition in ['blocked', 'low', 'high', 'rapid', 'surprise']:
        switch_data = generate_switching_test_data(
            n_trials=800,
            contexts=[0, 1, 2, 3],
            switch_condition=condition,
            label_noise=0.0,
            seed=456
        )
        save_dataset(switch_data, f'data/test_switch_{condition}.npz')
        
        n_switches = np.sum(switch_data['is_switch'])
        n_surprise = np.sum(switch_data['switch_type'] == 'surprise')
        print(f"  - {condition}: {n_switches} switches ({n_surprise} surprise)")
    
    # ===================================================================
    # 5. GENERALIZATION TEST (novel feature combinations)
    # ===================================================================
    print("\n[5/7] Generating generalization test (NOVEL COMBINATIONS)...")
    gen_test = generate_generalization_test(
        n_samples=500,
        held_out_combinations=held_out_combos,
        seed=999
    )
    save_dataset(gen_test, 'data/test_generalization.npz')
    print(f"  - Novel combinations: {held_out_combos}")
    print(f"  - All samples are unseen feature combinations")
    
    # ===================================================================
    # 6. ADVERSARIAL TEST (misleading irrelevant features)
    # ===================================================================
    print("\n[6/7] Generating adversarial test (MISLEADING FEATURES)...")
    adv_test = generate_adversarial_test(
        n_samples=500,
        seed=888
    )
    save_dataset(adv_test, 'data/test_adversarial.npz')
    print(f"  - All samples have misleading irrelevant features")
    print(f"  - Tests if models attend to correct features per context")
    
    # ===================================================================
    # 7. SUMMARY
    # ===================================================================
    print("\n" + "="*60)
    print("DATA GENERATION COMPLETE!")
    print("="*60)
    print("\n TRAINING DATA:")
    print(f"   data/train_data.npz ({len(train_data['shape'])} samples)")
    print(f"    - 15% label noise added")
    print(f"    - 30% feature correlation")
    print(f"    - Excludes held-out combinations: {held_out_combos}")
    
    print("\n VALIDATION DATA:")
    print(f"   data/val_data.npz ({len(val_data['shape'])} samples)")
    print(f"    - Clean (no noise)")
    
    print("\n STANDARD TEST DATA:")
    print(f"   data/test_data.npz ({len(test_data['shape'])} samples)")
    print(f"    - Clean (no noise)")
    
    print("\n SWITCHING TESTS:")
    print("   data/test_switch_blocked.npz (800 trials)")
    print("   data/test_switch_low.npz (800 trials)")
    print("   data/test_switch_high.npz (800 trials)")
    print("   data/test_switch_rapid.npz (800 trials) ")
    print("   data/test_switch_surprise.npz (800 trials) ")
    
    print("\n SPECIALIZED TESTS:")
    print("   data/test_generalization.npz (500 samples) ")
    print("    - Tests generalization to novel feature combinations")
    print("   data/test_adversarial.npz (500 samples) ")
    print("    - Tests robustness to misleading features")
    
    print("\n VISUALIZATIONS:")
    print("   data/train_data_visualization.png")
    
    print("\n" + "="*60)
    print(" NEXT STEPS:")
    print("  1. Train models with: python train.py")
    print("  2. Evaluate with: python evaluate.py")
    print("  3. Check results in: results/")
    print("="*60 + "\n")