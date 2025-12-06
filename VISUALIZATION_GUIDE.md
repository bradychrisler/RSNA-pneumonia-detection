# Training Visualization Guide

This guide explains the visualization plots generated from your training runs.

## Generated Visualizations

### 1. `training_curves.png` - 4-Panel Overview
This comprehensive plot shows:
- **Top Left**: Training loss over epochs for all folds
- **Top Right**: Validation loss over epochs for all folds  
- **Bottom Left**: Validation AUC over epochs (most important!)
- **Bottom Right**: Best validation AUC achieved per fold

**What to look for:**
- Training loss should decrease steadily
- Validation loss should decrease but may plateau or increase (overfitting)
- Validation AUC should increase and ideally plateau near the end
- Higher bars in the bottom right = better performing folds

### 2. `auc_comparison.png` - AUC Across Folds
Shows validation AUC progression for each fold on the same plot.

**What to look for:**
- All folds should follow similar patterns
- Higher AUC = better model performance
- The black dashed line shows the average across all folds
- Red line at 0.95 shows the 95% threshold

### 3. `performance_summary.png` - Summary Statistics
Three bar charts showing:
- **Left**: Final validation AUC per fold (last epoch)
- **Middle**: Best validation AUC per fold (peak performance)
- **Right**: Average metrics across all folds

**What to look for:**
- Consistency across folds (similar heights) = stable model
- Higher values = better performance
- Average best AUC should be > 0.95 for competitive results

## How to Generate

Run the visualization script:

```powershell
.\.venv\Scripts\python.exe scripts/visualize_training.py --output_dir outputs
```

The plots will be saved to the `visualizations/` directory.

## Interpreting Your Results

Based on your training:
- **Best Fold Performance**: ~95.8% AUC (Fold 1, Epoch 6)
- **Average Performance**: ~95%+ AUC across folds
- **Ensemble Benefit**: Averaging 5 folds should give ~96-97% AUC

## Tips for Improvement

1. **If AUC plateaus early**: Model may need more capacity or different architecture
2. **If validation loss increases while training loss decreases**: Overfitting - add regularization
3. **If folds vary widely**: Data split may be imbalanced - check fold creation
4. **If all folds perform similarly**: Good sign of model stability!

## Next Steps

- Use these visualizations in your competition report/presentation
- Compare different model architectures (EfficientNet vs ResNet50)
- Track improvements as you iterate on the model








