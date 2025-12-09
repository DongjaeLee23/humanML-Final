"""
Human Cognitive Data for Context-Dependent Learning

This document provides empirical findings from human cognition research
that can be used to compare with ML model performance.
"""

# ============================================================================
# 1. CONTEXT-DEPENDENT MEMORY (Godden & Baddeley, 1975)
# ============================================================================

GODDEN_BADDELEY_1975 = {
    "citation": "Godden, D. R., & Baddeley, A. D. (1975). Context-dependent memory in two natural environments: On land and underwater. British Journal of Psychology, 66(3), 325-331.",
    
    "description": """
    Classic study showing that memory is better when learning and testing 
    contexts match. Divers learned word lists either underwater or on land,
    then were tested in same or different context.
    """,
    
    "key_findings": {
        "matching_context": {
            "learned_underwater_tested_underwater": 13.5,  # mean words recalled
            "learned_land_tested_land": 13.4
        },
        "mismatching_context": {
            "learned_underwater_tested_land": 8.4,  # ~38% decrease
            "learned_land_tested_underwater": 8.6  # ~37% decrease
        },
        "context_effect_size": "~37-38% performance decrease when contexts mismatch"
    },
    
    "implications_for_ml": """
    - Models should show higher accuracy when context cues are consistent
    - Context switches should produce measurable performance drops
    - Expected switching cost: 20-40% accuracy decrease
    """
}


# ============================================================================
# 2. TASK SWITCHING COSTS (Monsell, 2003; Rogers & Monsell, 1995)
# ============================================================================

TASK_SWITCHING_DATA = {
    "citation": """
    Monsell, S. (2003). Task switching. Trends in Cognitive Sciences, 7(3), 134-140.
    Rogers, R. D., & Monsell, S. (1995). Costs of a predictable switch between simple cognitive tasks. Journal of Experimental Psychology: General, 124(2), 207.
    """,
    
    "description": """
    Humans show systematic performance costs when switching between tasks.
    Even when switches are predictable, there is a residual switching cost.
    """,
    
    "typical_switching_costs": {
        "reaction_time": {
            "switch_trials": "+150 to +200 ms compared to repeat trials",
            "percentage_increase": "15-30% slower on switch trials"
        },
        "accuracy": {
            "switch_trials": "2-8% lower accuracy on switch trials",
            "first_trial_after_switch": "Largest cost on trial immediately after switch",
            "decay": "Costs reduce over 2-3 trials after switch"
        }
    },
    
    "factors_affecting_cost": {
        "preparation_time": "With preparation, costs reduce by ~50% but never eliminate",
        "task_difficulty": "More complex tasks show larger switching costs",
        "practice": "Extensive practice reduces but doesn't eliminate costs",
        "predictability": "Unpredictable switches show larger costs"
    },
    
    "implications_for_ml": """
    Expected model behavior:
    - Accuracy should be 2-10% lower on switch trials vs. repeat trials
    - Effect should be immediate (first trial after switch)
    - High switching condition should show larger costs than low switching
    - Models WITHOUT context mechanisms should show larger costs or catastrophic performance
    """
}


# ============================================================================
# 3. RULE-BASED CATEGORIZATION (Nosofsky et al., 1994)
# ============================================================================

RULEX_DATA = {
    "citation": "Nosofsky, R. M., Palmeri, T. J., & McKinley, S. C. (1994). Rule-plus-exception model of classification learning. Psychological Review, 101(1), 53.",
    
    "description": """
    RULEX model proposes humans use explicit rules for categorization.
    When rules are appropriate, humans show:
    - Quick learning (within 10-20 trials)
    - Nearly perfect accuracy once rule is discovered
    - Minimal interference from exceptions
    """,
    
    "human_performance": {
        "rule_learning_speed": {
            "trials_to_criterion": "10-30 trials for simple rules",
            "final_accuracy": "95-100% once rule learned"
        },
        "context_switching": {
            "switch_cost": "Minimal if rule is explicitly signaled",
            "relearning": "Almost immediate if same rule used before"
        }
    },
    
    "implications_for_ml": """
    For simple rule-learning tasks like color/shape classification:
    - Context-aware models should reach >95% accuracy
    - Learning should be rapid (< 50 epochs)
    - Switching between known contexts should show minimal cost
    - Baseline models without context should show ~50-70% accuracy (confusion)
    """
}


# ============================================================================
# 4. ATTENTIONAL WEIGHTING IN CATEGORIZATION (Kruschke, 1992)
# ============================================================================

ATTENTION_DATA = {
    "citation": "Kruschke, J. K. (1992). ALCOVE: An exemplar-based connectionist model of category learning. Psychological Review, 99(1), 22.",
    
    "description": """
    Humans dynamically adjust attention to relevant dimensions based on task.
    In categorization, attention shifts to diagnostic features.
    """,
    
    "key_findings": {
        "dimensional_attention": {
            "relevant_dimension": "Attention weight ~0.8-0.9",
            "irrelevant_dimension": "Attention weight ~0.1-0.2",
            "learning_speed": "Attention shifts within 20-50 trials"
        },
        "context_effects": {
            "within_context": "Consistent attention to same dimension",
            "between_contexts": "Different attention profiles for different contexts",
            "flexibility": "Humans can maintain multiple attention profiles simultaneously"
        }
    },
    
    "implications_for_ml": """
    - Context-conditional models should learn different internal representations per context
    - Visualizations (t-SNE) should show separable clusters by context
    - Feature importance analysis should show context-dependent patterns
    """
}


# ============================================================================
# 5. EXPECTED ML MODEL PERFORMANCE BENCHMARKS
# ============================================================================

EXPECTED_MODEL_PERFORMANCE = {
    "Model 1: Baseline (No Context)": {
        "overall_accuracy": "50-70%",
        "context_0_accuracy": "50-65%",
        "context_1_accuracy": "50-65%",
        "explanation": "Should struggle due to conflicting training signals. May learn one context at expense of other, or average between them.",
        "cross_context_confusion": "60-90% of errors due to applying wrong rule",
        "switching_cost": "Large and variable, may show catastrophic interference"
    },
    
    "Model 2: Context-Conditional": {
        "overall_accuracy": "85-98%",
        "context_0_accuracy": "85-98%",
        "context_1_accuracy": "85-98%",
        "explanation": "Should learn well with explicit context input. May show slight imbalance between contexts.",
        "cross_context_confusion": "20-40% of errors due to applying wrong rule",
        "switching_cost": "Moderate (5-15%), similar to human task switching"
    },
    
    "Model 3: Mixture-of-Experts": {
        "overall_accuracy": "90-100%",
        "context_0_accuracy": "90-100%",
        "context_1_accuracy": "90-100%",
        "explanation": "Should excel due to architectural separation. Each expert specializes in one context.",
        "cross_context_confusion": "<10% of errors due to applying wrong rule",
        "switching_cost": "Minimal (<5%), experts don't interfere"
    }
}


# ============================================================================
# 6. HUMAN VS. MODEL COMPARISON FRAMEWORK
# ============================================================================

COMPARISON_FRAMEWORK = {
    "Metric 1: Overall Accuracy": {
        "human_benchmark": "95-100% (with practice)",
        "model_ranking_expected": "MoE > Context-Conditional > Baseline",
        "interpretation": "Models approaching human-level should achieve >90%"
    },
    
    "Metric 2: Context Balance": {
        "human_benchmark": "Equal performance across contexts (~95% each)",
        "model_ranking_expected": "MoE shows best balance, Baseline shows worst",
        "interpretation": "Difference <5% suggests good context learning"
    },
    
    "Metric 3: Switching Cost": {
        "human_benchmark": "2-8% accuracy drop on switch trials",
        "model_ranking_expected": "MoE < Context-Conditional < Baseline",
        "interpretation": "Models with 5-15% cost match human switching costs"
    },
    
    "Metric 4: Cross-Context Confusion": {
        "human_benchmark": "<10% of errors due to wrong rule application",
        "model_ranking_expected": "MoE < Context-Conditional << Baseline",
        "interpretation": "Low confusion indicates successful context separation"
    },
    
    "Metric 5: Representation Separation": {
        "human_benchmark": "Distinct neural patterns for different contexts (fMRI studies)",
        "model_ranking_expected": "MoE and Context-Conditional show separation, Baseline shows overlap",
        "interpretation": "Separable t-SNE clusters indicate context-dependent representations"
    }
}


# ============================================================================
# 7. SPECIFIC PREDICTIONS FOR YOUR PROJECT
# ============================================================================

PROJECT_PREDICTIONS = {
    "Hypothesis 1": {
        "prediction": "Model 2 and Model 3 will significantly outperform Model 1",
        "quantitative": "Model 2 & 3: >85% accuracy; Model 1: <70% accuracy",
        "statistical_test": "One-way ANOVA with post-hoc comparisons",
        "human_parallel": "Humans given task instructions (context) perform at ceiling"
    },
    
    "Hypothesis 2": {
        "prediction": "Model 3 (MoE) will show smallest switching costs",
        "quantitative": "MoE: <5% cost; Context-Conditional: 5-15%; Baseline: >20%",
        "statistical_test": "Compare repeat vs. switch trial accuracy within models",
        "human_parallel": "Matches human switching costs (2-8%)"
    },
    
    "Hypothesis 3": {
        "prediction": "Models 2 & 3 will show separable context representations",
        "quantitative": "Silhouette score >0.5 for context clusters in t-SNE",
        "visualization": "Clear clustering by context in t-SNE plots",
        "human_parallel": "Analogous to distinct neural activation patterns in fMRI"
    },
    
    "Hypothesis 4": {
        "prediction": "Model 1 will show high cross-context confusion",
        "quantitative": ">60% of errors due to applying wrong context rule",
        "interpretation": "Indicates model learned one rule at expense of other, or mixed them",
        "human_parallel": "Humans without context cues show similar confusion"
    }
}


# ============================================================================
# 8. HOW TO USE THIS DATA IN YOUR PAPER
# ============================================================================

PAPER_USAGE_GUIDE = """
INTRODUCTION:
- Cite Godden & Baddeley (1975) for context-dependent learning in humans
- Cite Monsell (2003) for task switching costs
- Cite Nosofsky et al. (1994) for rule-based categorization

METHODS - Hypotheses Section:
- Reference expected performance ranges from EXPECTED_MODEL_PERFORMANCE
- State predictions from PROJECT_PREDICTIONS

RESULTS:
- Compare your model accuracy to human benchmarks (95-100%)
- Compare switching costs to human range (2-8%)
- Report whether models show human-like patterns

DISCUSSION:
- If Model 3 > Model 2 > Model 1: "Consistent with modular cognitive theories"
- If switching costs match humans: "Suggests similar computational principles"
- If representations show separation: "Analogous to distinct neural patterns in humans"
- Discuss any discrepancies with human data and what they reveal

EXAMPLE SENTENCES FOR YOUR PAPER:

"Humans exhibit robust context-dependent learning, showing approximately 37% 
performance decrease when learning and testing contexts mismatch (Godden & 
Baddeley, 1975). We hypothesize that neural networks require explicit context 
mechanisms to approach human-like flexibility."

"Prior research on task switching demonstrates that humans show 2-8% accuracy 
costs on switch trials compared to repeat trials (Monsell, 2003). We evaluate 
whether our models exhibit similar switching costs, which would suggest they 
employ comparable computational strategies for context-based selection."

"The RULEX model (Nosofsky et al., 1994) proposes that humans learn explicit 
rules for categorization, achieving 95-100% accuracy on simple rule-learning 
tasks. We expect context-aware models to reach similar performance levels, 
while baseline models without context information should show substantially 
lower accuracy."
"""


# ============================================================================
# 9. ADDITIONAL REFERENCES FOR YOUR PAPER
# ============================================================================

ADDITIONAL_REFERENCES = [
    {
        "citation": "Smith, E. E., & Jonides, J. (1999). Storage and executive processes in the frontal lobes. Science, 283(5408), 1657-1661.",
        "relevance": "Neural basis of task switching and executive control",
        "key_finding": "Different brain regions for maintaining vs. switching task sets"
    },
    {
        "citation": "Meiran, N. (1996). Reconfiguration of processing mode prior to task performance. Journal of Experimental Psychology: Learning, Memory, and Cognition, 22(6), 1423.",
        "relevance": "Preparation effects on task switching",
        "key_finding": "Advance preparation reduces but doesn't eliminate switching costs"
    },
    {
        "citation": "Allport, A., Styles, E. A., & Hsieh, S. (1994). Shifting intentional set: Exploring the dynamic control of tasks. Attention and Performance XV, 15, 421-452.",
        "relevance": "Task-set inertia and persistence of previous task sets",
        "key_finding": "Previous task sets interfere with new tasks (analogous to your baseline model)"
    },
    {
        "citation": "Badre, D., & Wagner, A. D. (2006). Computational and neurobiological mechanisms underlying cognitive flexibility. PNAS, 103(18), 7186-7191.",
        "relevance": "Neuroscience perspective on context-dependent processing",
        "key_finding": "Hierarchical control structures support flexible behavior"
    }
]


# ============================================================================
# EXPORT FOR USE IN ANALYSIS SCRIPTS
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("HUMAN COGNITIVE BENCHMARKS FOR CONTEXT-DEPENDENT LEARNING")
    print("="*70 + "\n")
    
    print("Expected Model Performance:")
    for model, metrics in EXPECTED_MODEL_PERFORMANCE.items():
        print(f"\n{model}:")
        for metric, value in metrics.items():
            if metric != 'explanation':
                print(f"  {metric}: {value}")
    
    print("\n" + "="*70)
    print("Key Human Findings:")
    print("="*70)
    print(f"\n1. Context-dependent memory: ~37% decrease when contexts mismatch")
    print(f"2. Task switching: 2-8% accuracy cost on switch trials")
    print(f"3. Rule learning: 95-100% accuracy once rule acquired")
    print(f"4. Attention: Different internal representations per context")
    
    print("\n" + "="*70)
    print("Paper Writing Guidance:")
    print("="*70)
    print(PAPER_USAGE_GUIDE)
    
    print("\n" + "="*70)
    print("Use these benchmarks to contextualize your ML results!")
    print("="*70 + "\n")
