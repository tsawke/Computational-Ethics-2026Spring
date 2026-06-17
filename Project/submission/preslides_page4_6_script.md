# Presentation Script for Pages 4-6

## Page 4: Mitigation Method

Now Let's will talk about our mitigation method.

Our final pipeline contains four parts: joint reweighting, LightGBM, sigmoid calibration, and group-specific thresholds.

First, we use joint reweighting based on `SEX` and `EMPLOYED`. 

The benchmark model shows that employed Female examples are missed more often, so we want the model to pay more attention to this group during training.

We balance the four group-label combinations: Male employed, Male not employed, Female employed, and Female not employed.

Plus, We also add a small 1.05 weight boost to Female-positive examples. This is a mild adjustment, because we want to reduce the false-negative problem without hurting overall performance too much.

Then we train a LightGBM model. We choose LightGBM because it works well on tabular data and supports sample weights directly.

After that, we apply sigmoid calibration to make the predicted probabilities more reliable.

Finally, we use group-specific thresholds: 0.4225 for Male and 0.5450 for Female. This post-processing step helps us improve fairness-related metrics while keeping accuracy stable.

One limitation is that the final decision rule uses `SEX` at inference time. This may help fairness metrics, but it would need careful ethical review before real deployment.

## Page 5: Evaluation Result

Next, let's look at the evaluation result.

We use a sliced evaluation rule. A metric is counted as improved only if both Male and Female groups improve. This makes the evaluation stricter than only looking at the overall score.

In the final result, 11 out of 13 sliced metrics improved. This means the mitigation method improves most group-level measurements, not just one single metric.

The two failed metrics are FPR and TNR. So the model is not perfectly fair. It improves some types of errors, especially false negatives, but it also creates a tradeoff on negative-class predictions.

The main gain is shown by two numbers. Accuracy improves slightly from 0.8206 to 0.8244, so we do not lose predictive performance.

More importantly, the FNR gap decreases from 0.0885 to 0.0768. This means the model becomes less unequal in missing actually employed people across Male and Female groups.

Overall, the result supports our main question: we can reduce the Male/Female error difference while maintaining predictive performance.

## Page 6: Summary

To summarize, our final model improves 11 of the 13 sliced metrics and reduces the Female false-negative disadvantage.

Ethically, the main improvement is that the model is less likely to miss employed Female examples. This matters because false negatives could lead to biased conclusions about employment patterns.

3We also reduce the selection-rate gap, so the positive prediction rates between Male and Female groups become closer.

But we still need caution. The FPR gap becomes worse, so fairness improves in some dimensions but not all. Also, our method uses `SEX` during inference through group-specific thresholds, which needs deployment review.

So our conclusion is: the mitigation method is effective, but not perfect. It reduces the most important bias we observed while keeping accuracy stable. At the same time, it shows that fairness should be evaluated with multiple metrics, not just one score.
