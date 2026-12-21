# How to Build a Machine Learning Framework for Your Team

A manager’s guide to training models, comparing results and running experiments with AI agents.

By William Hatcher

![Agents submit a configuration to the training workflow. It saves a model artifact for evaluation. Run B fails a check, and the leaderboard ranks A, C and the current model.](assets/ml-framework-guide/01-model-artifact.png)

*An agent submits a configuration to the same training workflow the team uses. The evaluator applies the rules we agreed on before the experiment.*

Experimentation is central to machine learning. Yet a team can easily spend more time building data pipelines, writing training loops and getting a model into production than testing ideas. Then the next model comes along and much of that work starts all over again.

As a manager, I need to understand how someone on my team trained and evaluated a model before I can recommend deploying it. I need the same context as a colleague picking up their work. When everyone writes their own pipeline, I can spend most of a review tracing two sets of code just to find out whether we tested both models on the same data.

Engineering teams usually agree on how to test, review and ship code while giving each engineer room to decide how to solve a problem. A machine learning pipeline is software too. Why do we so often leave the entire process up to each data scientist?

That’s why I think companies should invest in their own **machine learning framework**. AI coding tools have made it cheaper to adapt existing libraries to our data and the experiments we run most often. Data scientists and AI agents can then use the same workflow to run experiments, compare results and keep track of what they’ve already tried.

A framework can cover more than training. Someone has to prepare and maintain data the team can trust, even if there’s no dedicated data engineering team. Once a model is ready, we need a way to deploy it and enough observability to know how it performs in production. This article focuses on **training and experimentation** between those two stages.

- [Which parts of training should the team share?](#1-which-parts-of-training-should-the-team-share)
- [What should a data scientist be able to change?](#2-what-should-a-data-scientist-be-able-to-change)
- [How do we decide whether a model is better?](#3-how-do-we-decide-whether-a-model-is-better)
- [Which tasks can we delegate to AI agents?](#4-which-tasks-can-we-delegate-to-ai-agents)

## 1. Which parts of training should the team share?

In most supervised learning projects, training starts with a **dataset** and ends with a **model artifact**, a package we can load to make predictions on new data. Between the two, we decide how to split the data, transform the inputs, fit the model and use its predictions.

I’d share the code that runs those steps, records the results and packages the model. That’s our **training workflow**. Once the team agrees on what each step takes in and what it returns, a data scientist can change one step without having to rewrite the others.

If I want to try a different loss function, for instance, I should be able to change that one setting and rerun the experiment. The framework should know which data to train on, how to evaluate both versions and where to save the results so a colleague can compare them.

![The training workflow starts with a dataset. Split the data, prepare the features and fit the model. Optionally calibrate probabilities and postprocess predictions before saving the model artifact.](assets/ml-framework-revised/02-workflow.png)

*The fitted model can go straight into the artifact. Some applications also need calibrated probabilities or a rule for turning a score into a decision.*

**1. Define the dataset.** Decide what you want to predict (the **target**) and when you need the prediction. For each input (a **feature**), ask whether you could have known its value at that moment. Using information that arrived later is a form of **data leakage**. It can make a model look more accurate in testing than it will be in production.

**2. Split the data.** How will the model be used? If it will predict future events, train on earlier observations and evaluate on later ones. If it needs to work for customers it has never seen, keep each customer’s entire history in one split. Save the split so everyone can use it again.

**3. Prepare the features.** Scaling numerical inputs can help a regularized linear model, while a tree can usually use the original values. For categories, **one-hot encoding** creates an indicator for each category. **Ordinal encoding** preserves a meaningful order, such as low, medium and high. Some models handle categories directly. We [fit any learned transformations on the training data](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) and save them with the model.

**4. Fit the model.** We choose the algorithm and decide which observations it learns from. We might filter out records from a process we’ve retired or sample rare cases more often. I’d make those changes only within the training split. Validation and test data should retain the mix of cases we expect in production. That’s how we find out whether the change helps the model generalize.

We can also give certain observations more weight in the **loss function**, which determines how much each error counts during training. Or we can design a loss around a business decision. Suppose we’re forecasting demand. Each unit we fall short costs $8 in lost margin, while each excess unit costs $2 to store. A custom loss can penalize a shortage four times as heavily as an equal surplus. Then we can test whether the forecast actually lowers our total cost.

The last two steps are optional.

**5. Calibrate probabilities.** A model can rank cases correctly and still overestimate how often an event will happen. If we use its probabilities to estimate costs, that matters. A [calibrator](https://scikit-learn.org/stable/modules/calibration.html) learns to adjust those probabilities using predictions for observations the model didn’t train on.

**6. Postprocess the prediction.** A product might need a yes or no answer, a ranked list or a forecast in the original units. A threshold, a ranking rule or an inverse transformation turns the model’s output into the form the application needs.

**What goes into the artifact?** We save the **prediction pipeline**, the fitted model and all the transformations it needs to make predictions on new inputs. Splitting the data and sampling the training set happen only during training.

To keep the workflow **modular**, I’d give components that do the same job a common interface. For a preprocessor, `fit` learns from the training data and `transform` applies what it learned to new inputs. Once we agree on what those methods accept and return, anyone can add an encoder without changing the trainer or the evaluation code.

### What else can we learn from the same pipeline?

The first two tasks I’d build are **train** and **evaluate**. Training fits the pipeline and saves it. Evaluation loads a saved pipeline, makes predictions on a dataset and calculates the metrics we care about.

Some questions take several training runs to answer. We can reuse the same trainer for all of them.

![One pipeline can produce a model artifact, cross-validation scores, a validation curve, a learning curve or a time-based learning curve.](assets/ml-framework-revised/03-tasks.png)

*Training returns a fitted model. The other tasks repeat training to show how the score changes as we vary one part of the experiment.*

**How much does the result depend on the split?** In [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), each split, or **fold**, gives us data for training and a separate sample for validation. I’d compare candidates on the same folds and look at the spread of their scores. An average can hide a model that wins on one split and loses on every other one.

**How much data do we need?** A [learning curve](https://scikit-learn.org/stable/modules/learning_curve.html) shows how performance changes as we increase the training sample. A **time-based learning curve** asks how much history is useful. We keep the validation dates and the end of the training period fixed, then extend the start date further into the past.

**How often should we retrain?** Keep the training window the same length, but move it back a month at a time. Score every model on the same validation period. If performance drops sharply when the newest training data is two months old, I’d repeat the test across several periods to see whether retraining more often is worth the cost.

**Which settings matter?** A **validation curve** shows how training and validation scores change as we vary one hyperparameter, like tree depth. We can use it to narrow the range before tuning several hyperparameters together. For **feature selection**, we can repeat a comparison with and without a group of features to see whether they’re worth maintaining.

**Would fine-tuning help?** With a pretrained model, we can continue training on our own data, updating some or all of the weights the model has already learned. I’d compare the original model with the fine-tuned version on the same validation set to see what we gained.

**Has the data changed?** With **adversarial validation** we train a separate classifier to distinguish older observations from newer ones. If it succeeds, the features it relies on give us a place to look for what changed.

We can build all these experiments from the same four components. The **dataset** supplies the observations. The **pipeline** defines how to turn inputs into predictions. The **trainer** fits that pipeline once. The **task** decides how often to call the trainer, what to vary and what to return.

I’d standardize how each task reports its results. For every **run ID**, I’d record the configuration, the versions of the data and code, and the splits we used. Training adds a link to the model artifact. Cross-validation adds scores by fold. A validation curve adds the parameter value for each score. That structure lets one evaluation tool read all three results.

### What do we save after training?

An engineer should be able to load the artifact on another machine, pass in the same inputs and get the same predictions. That’s true whether the model handles one request at a time or scores a batch of records overnight. Here’s what I’d put in the package for a Python model.

```text
model/
├── pipeline.joblib
├── model_code/
│   ├── __init__.py
│   ├── adapter.py  # optional
│   ├── transforms.py
│   ├── estimator.py
│   └── postprocess.py
├── requirements.txt
├── recipe.yaml
├── schema.json
└── checks/
    ├── inputs.json
    └── expected.json
```

**The fitted pipeline and its code.** Here `pipeline.joblib` holds the model and its fitted transformations. Python needs to find the [class definition](https://docs.python.org/3/library/pickle.html#what-can-be-pickled-and-unpickled) of any custom transformer, so we keep the module paths we used during training.

**An optional adapter.** If the application sends nested JSON, `adapter.py` can put the fields into a pandas DataFrame with the right names and types. Transformations that learn from the training data belong inside the fitted pipeline.

**The environment and the recipe.** Pin the dependencies in `requirements.txt`. In `recipe.yaml`, record the Python version, what to load, which prediction method to call and a link to the training run. With [pickle-based formats such as joblib](https://scikit-learn.org/stable/model_persistence.html), only load artifacts from a trusted source.

**The inputs, outputs and a check.** The schema defines what the artifact accepts and returns. In `checks/` I’d save representative inputs and the predictions we expect. We can run that check in a clean environment with only the declared dependencies. That gives the team a way to verify the handoff before anyone integrates the model into an application.

### An example from fraud detection

Suppose we work at an online grocery store. Most fraudulent orders come from new accounts, but we’re seeing a rise in **account takeovers**. Fraudsters are placing orders through accounts our regular customers have used for years.

We can catch more takeovers by lowering the score at which we block an order. The problem is that we also block more of our regular customers’ own purchases. Repeated **false positives** can cost us a family’s weekly grocery orders. I’d want to know how often we make that mistake on existing accounts, even when the overall numbers improve.

Our first model used logistic regression because it was a good fit for the infrastructure we had. At the time, the checkout service had to calculate the score itself using the coefficients we gave the engineers.

Our engineering team has since built an endpoint that can load a trained model. That opens up options like **XGBoost**, whose trees can learn how features interact. A new device, for instance, may carry more risk when the delivery address is also new.

We also have 32 new features and a year of labeled orders. I’d use the same workflow for three runs, changing one thing at a time. We’ll compare all four models on the same test set.

<a name="runs"></a>

| Run | Model | Features | Training data |
|:---|:---|---:|---:|
| Current | Logistic regression | 8 | 3 months |
| A | XGBoost | 8 | 3 months |
| B | XGBoost | 40 | 3 months |
| C | XGBoost | 40 | 12 months |

## 2. What should a data scientist be able to change?

A [**declarative workflow**](https://arxiv.org/abs/2107.08148) separates the description of an experiment from the code that runs it. A data scientist specifies the inputs, transformations, model and training settings in a configuration. The framework assembles the pipeline and runs it. To review two experiments, we can start by comparing their configurations.

Uber introduced [Ludwig](https://www.uber.com/us/en/blog/introducing-ludwig/) in 2019 with a way to declare input features and prediction targets in YAML. NVIDIA’s [NeMo](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/starthere/fundamentals.html) uses configuration to define both the model and the trainer. The two frameworks share a design principle, but each defines its own set of choices.

**The hardest part of making a workflow declarative is deciding what to parameterize.** The table above leaves one question open. How well would our current logistic regression perform with Run B’s 40 features?

I’d want to start from B, replace [XGBoost](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html) with logistic regression and keep the preprocessing, training dates and evaluation exactly the same. If choosing a model also determines which features it gets, I can’t make that comparison.

Here’s how I’d separate those decisions.

- The **dataset** specifies which observations to use, which columns are features and what we want to predict.
- The [**pipeline**](https://scikit-learn.org/stable/modules/compose.html) specifies how to transform each input, which model to fit and whether to calibrate its predictions.
- The **trainer** controls how we sample or weight the training examples and when to stop training.

I’ve kept the fraud example simple so it’s easy to see how the dataset, pipeline and trainer fit together. With a more complex model, we could use the same approach to compare two neural network architectures while keeping the training data and evaluation fixed.

The excerpts below show **Run B** in Python and YAML. The target, `is_fraud`, tells us whether fraud was confirmed within 30 days.

![Run B in Python and YAML. Both excerpts show five of the 40 inputs, one-hot encoding for payment method and device type, and an XGBoost classifier with 500 trees.](assets/ml-framework-revised/04-declarative.png)

*Three of Run B’s new inputs are highlighted. We use the order count as it is and one-hot encode the payment method and device type.*

I’d save the settings the framework actually used, including the defaults. Otherwise, a library upgrade could change the learning rate without leaving any trace in the two configurations I’m reviewing.

### Trying a new preprocessor

A configuration file can only describe options we’ve made available. What happens when a data scientist wants to try a transformation nobody has written yet?

I’d let them supply a Python module with the experiment. At the start of the job, the framework registers the transformation under a name the configuration can refer to. This **registry** lasts for one run, so a project can try new code without changing how anyone else trains a model.

Before we rely on the result, I’d check that we can save the new pipeline, load it on another machine and reproduce the predictions. I’d leave the code with the project until a second team needs it.

### Choosing a task and a profile

The `train` task fits the pipeline and saves the model. The **profile** tells the framework where to run it. In this example, we’ve defined two profiles in `mlproject.yaml`. I can train on my laptop with `local` or send the same job to SageMaker with `remote`.

```sh
ml run fraud.b --task train --profile local
ml run fraud.b --task train --profile remote
```

We set the maximum tree depth to 6. Does that choice hold up over time? Would shallower trees do just as well?

In `fraud.b.yaml`, we list `train` and both validation tasks under **`tasks`**, at the same level as `dataset`, `pipeline` and `trainer`.

```yaml
tasks:
  train:
    outputs: {predictions: true}
  cross_validation:
    folds: 5
    splitter: forward_time
  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.depth
    values: [2, 4, 6, 8, 10]
```

Since `fraud.b.yaml` sets `profile: local` by default, we can run both checks locally by changing just `--task`.

```sh
ml run fraud.b --task cross_validation
ml run fraud.b --task validation_curves
```

The first command checks depth 6 across five periods. Each time, we train on earlier data and validate on the period that follows. The second command compares five depths. The line `cv: cross_validation` tells it to reuse the same splits, so we can see whether a shallower tree did better consistently or just had one exceptionally good period.

## 3. How do we decide whether a model is better?

I’d use **model metrics** to choose a candidate for a live test and **business metrics** to decide whether it should replace the model in production.

Take **recall**, the share of fraudulent orders we catch. Suppose the two models agree on every fraudulent order from last month except 11. Our current model would block one $500 order. The new model would block the other ten, worth $20 each. The new model catches nine more cases, so recall goes up. But the value of the fraud we stop on those 11 orders falls from $500 to $200.

Past orders can tell us how much fraud we would have stopped. They can’t tell us whether a regular customer would come back after we declined a legitimate purchase. In a live test, I’d want to see fraud losses per 1,000 checkout attempts fall without a drop in checkout completion or the share of customers who buy again within 30 days.

### What should the evaluator optimize?

In the validation curve, we used log loss to compare probability estimates. For the leaderboard, I’d maximize **recall at 5% FPR**. What’s the largest share of fraudulent orders we can catch while blocking at most 5% of legitimate orders?

The evaluator calculates this metric from each model’s scores and the labels. Run A catches 840 of 1,000 fraudulent orders (**84% recall**) and flags 400 of 10,000 legitimate orders (**4% false positive rate**, or FPR). The 5% is a ceiling, so I’d report the actual rate alongside recall.

I’d add one more rule to protect regular customers. On **existing accounts** (at least 90 days old), the current model blocks 4% of legitimate orders. We check each candidate against that **4% limit** using the same [decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html) we used to measure its overall recall.

### Comparing models on the same data

If two people on the team use different validation splits, their best scores can be hard to compare. One may have tested a model on a particularly easy period. A shared **leaderboard** lets each person choose how to train and tune a model while giving everyone the same final comparison.

For each version of the leaderboard, **we fix the test data, labels and scoring rules**. When we have enough data, I’d reserve a separate period for a final check on the model we choose.

![Training includes validation and early stopping. The fixed leaderboard test set is reused to rank candidates. When enough data is available, a separate production holdout is scored only after the model and threshold are frozen.](assets/ml-framework-guide/05-evaluation.png)

*A time-based split when we have enough data for all three stages. Only the training period is divided into folds.*

- **Training and validation.** We fit models, tune parameters and decide when to stop training. Each cross-validation fold has its own validation rows.
- **Leaderboard test set.** The evaluator reports recall at 5% FPR and checks the false positive rate on existing accounts at each model’s threshold. We use the results to choose between models, so this set becomes part of development.
- **Production holdout.** Once we’ve chosen a candidate, we freeze the artifact and threshold. Then we compare the candidate with the current model on data nobody has used to make those choices.

### What if we don’t have enough data?

What matters here is how many examples we have of the events we care about. If we split a handful of rare cases across two test periods, a single prediction could change the conclusion in either one.

In that situation, I’d keep one fixed set for the leaderboard and skip the separate holdout. I’d do most of the experimentation inside cross-validation and send only the strongest candidates to the leaderboard. Each time we use a score to decide what to try next, we learn something about those particular orders. We can [overfit the test set](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/) even if the estimator never trained on a single one of them.

For an independent check, we can freeze the model and threshold and score new orders alongside the current model. The current model still makes the decisions. Once the 30-day reporting window closes, we can compare the predictions on orders whose outcomes we can observe.

### Where did we gain and where did we lose?

Checkout completion can rise overall even as it falls for regular customers. Each segment’s weight in the overall rate depends on its share of checkout attempts. A smaller segment may barely move the average and still account for a large share of revenue.

I’d make **segment analysis** part of every model review. Before training, we agree on which segments to track and what would rule out a model. For each segment, the evaluator compares the number and rate of errors for the current model and the candidate. We use the same segments to measure business results in a live test.

Run B raises recall at 5% FPR from 79% to 89%. Of the 300 orders linked to account takeovers, it catches 255, up from 210. It also blocks **50 fewer legitimate orders** overall. Which customers see fewer false alarms?

| False alarms | Current | Run B | Change |
|:---|---:|---:|---:|
| New accounts | 180 (9%) | 50 (2.5%) | −130 |
| Existing accounts | 320 (4%) | 400 (5%) | +80 |
| All accounts | 500 (5%) | 450 (4.5%) | −50 |

Run B flags 130 fewer of the 2,000 legitimate orders on new accounts. For the 8,000 legitimate orders on existing accounts, the false positive rate rises from 4% to 5%. That one percentage point means **80 more blocked purchases**. I’d rule out B because it exceeds the 4% limit we set for existing accounts.

I’d also investigate possible **model bias**. In this test, Run B was twice as likely to block a legitimate order on an existing account as on a new one. Does that gap persist when we compare similar orders across several weeks? How many customers would we have turned away more than once?

### Can we trust the probabilities?

Two models can flag exactly the same orders and still assign them very different probabilities. If the business uses those probabilities, I’d also check **calibration**. Within each segment, we group orders with similar predicted probabilities and compare the average prediction with the fraction that turned out to be fraudulent.

For one group, Run B predicted 78% on average and the observed rate was 75.8%. That’s a gap of 2.2 percentage points. If the model underestimated risk in another group, the overall average could look fine.

We agree in advance on the groups, the minimum number of observations and the largest gap we’ll accept. Here the limit is three percentage points in any required group. If there’s too little data to judge, the evaluator flags the result for review.

### Ranking the models that passed

The leaderboard ranks the models that passed our checks. The **experiment logbook** keeps a record of every run. If a colleague suggests using device history six months from now, I’d like them to find B and see what happened to existing customers.

We can use a tool like [Weights & Biases](https://wandb.ai/site/experiment-tracking/) to save the configuration, scores, threshold and findings together.

![A and C tie on recall. A has higher precision. Run B catches the most fraud, but flags 5% of legitimate orders on existing accounts, above the 4% limit.](assets/ml-framework-revised/06-leaderboard.png)

*We rank eligible models by recall at 5% FPR. All four scored the same 11,000 orders. The numbers are illustrative.*

A and C both caught 840 fraudulent orders. To break the tie, we use **precision**, the share of flagged orders that were fraudulent. A flagged 1,240 orders in total, so its precision was 67.7%. C flagged 1,320, giving it 63.6%. A caught just as much fraud while blocking 80 fewer legitimate orders.

I’d take A to the production holdout. I’d also keep working on B. Can we keep the gains on account takeovers without blocking more of our regular customers?

## 4. Which tasks can we delegate to AI agents?

I’d been training and evaluating models this way for years before I started using AI agents. One reason I built a shared workflow was to make it easy for a colleague to pick up an experiment where I’d left off.

As agents became more capable, I started bringing them into that same workflow. An agent can read the logbook, compare past runs and suggest what to try next. Because the workflow is **declarative**, I can put the agent’s proposed configuration next to the one I used last time and see exactly what would change.

Once we agree on what to try, the agent runs the experiment. The evaluator scores the model on the same data and applies the same rules as before. That leaves us time in the review to discuss what the result means and what we still can’t explain.

### What do we put in a skill?

A **skill** is a reusable set of instructions that tells an agent when and how to carry out a task. With [Claude Code](https://code.claude.com/docs/en/skills) or [Codex](https://developers.openai.com/codex/skills/), we can write those instructions in a `SKILL.md` file.

I’d organize the skills around the work we want to delegate.

- **Review past experiments.** Find related runs, check whether we can compare them and read the findings the team recorded.
- **Propose an experiment.** Explain what the evidence suggests, what’s still uncertain and which comparison could resolve it.
- **Create a new estimator.** Check whether an estimator in the [registry](#trying-a-new-preprocessor) already supports the change. If it does, update the configuration. Otherwise, implement a new estimator in the project and register it under its own name.
- **Run the comparison.** Validate the configuration, run the task and compare the results with the baseline, including the segments we care about.
- **Record the findings.** Link the conclusion to the runs that support it and note any questions we left open.

I’d include a working example in the estimator skill. For a custom random forest, the agent would decorate the class with `@register.estimator("forest")` and export it from the project’s `estimators` package. Anyone on the team could then select it by setting `pipeline.estimator.name` to `forest` in YAML. I’d have the agent verify that the pipeline makes the same predictions after we save and reload it.

The agent’s **harness** connects it to the tools it needs and enforces the rules the team has agreed on. For example, the agent can submit a model for evaluation while the team controls the test set and scoring rules. For a long training job, we can also set a time limit.

### One question can take several runs

An **experiment** groups the work we do to answer one question. Each task gets its own **run ID**. If an agent runs a validation curve, then trains a model with the chosen settings, I want to see both results and how one led to the other.

For the grocery store, I’d group A, B and C under `order-features`. Each run records who requested it, which configuration it used and where to find its outputs.

### What does the evidence suggest we try next?

Comparing [Runs A and B](#runs), the agent finds that B caught 25 more orders linked to account takeovers. It also flagged 120 more legitimate orders on existing accounts. **Did the same features cause both changes?**

The agent notices that we introduced all 32 features at once. It proposes two more runs. One would add only purchase history to A. The other would add only device and payment information. With A and B, we’d have all four combinations and could see whether the extra false alarms appear only when we use both sets together.

The fraud team has a hunch that B is blocking regular customers who’ve changed phones. We agree to check how often A and B flagged legitimate orders placed on a new device for delivery to a familiar address. The agent can do that with the predictions we’ve already saved, then track the same group in both new runs.

![Run B’s logbook. The agent proposes testing each set of features separately. The team adds a check for false alarms on orders placed from a new device for delivery to a familiar address.](assets/ml-framework-revised/07-logbook.png)

*The logbook records why the agent proposed two more runs and what the team added to the comparison.*

### Checking the candidate before deployment

The team makes the final comparison. Once we choose a candidate, we freeze its artifact and threshold. If we reserved a production holdout, the evaluation service scores the candidate and current model on that same untouched data. The agent running experiments has no access to the holdout.

If Run A holds up, I’d recommend a live test. We still need to find out whether it reduces fraud losses without costing us repeat business. I’d compare fraud losses per 1,000 checkout attempts, checkout completion and the share of regular customers who buy again within 30 days.

## Why I keep building this framework

At Cornershop, we were a small team of data scientists building fraud models for several countries. One question we had was whether we’d catch more fraud in Mexico by training on Mexican orders alone or by including orders from other countries.

If a colleague had already trained one of those models, I wanted to be able to pick up their experiment and run the other half of the comparison. That’s why we started building our first framework. We could try a lot more ideas if we could build on each other’s work.

After Uber acquired Cornershop, I joined Uber’s grocery fraud team. That’s where I first worked with **declarative machine learning**. I trained neural networks there and could change the inputs, the transformations and even the architecture of the network in a configuration file. I loved working that way. I took the idea back to Cornershop to finish the framework we’d started.

Ten years after working on PC Factory’s distribution system for my thesis, I returned as a consultant. Every day, the distribution team had to decide how many units of each product to ship to each store. I built the optimizer that calculated those quantities and the web application the team used to review its recommendations.

Two stores with the same sales forecast could need very different shipments today. The optimizer had to account for how much stock each store had on hand and how long that stock had to last until the next delivery. When the warehouse couldn’t cover every store’s needs, the optimizer had to decide how to divide the available stock among them.

I built three models to forecast sales over the next 14 days for each product at each store. One estimated the probability of selling at least one unit. The other two estimated how many units would sell, one for lower sales volumes and one for higher volumes.

At Cornershop, I’d needed a framework so we could work together. At PC Factory, I needed one because I was working alone. With the optimizer and the web application to deliver as well, I built a smaller version that let me swap out any of the three models in the configuration and see whether the final forecast improved.

When I joined Galgo to build the data science team, one of the first things I did was set up two repositories. One contained the training workflow I’ve described here. The other let us load the artifact we’d just evaluated into a service and make predictions available through an endpoint.

We put five real-time models and three or four batch models into production. Alongside our pricing and credit risk models, we had two fraud models, one for onboarding and one for checkout. A daily conversion model helped the sales team prioritize leads. The collections team used a batch model to prioritize its work, too.

I later joined Mercado Libre in a senior staff product role on the Search Ads team. Our bidder used a **correction factor** to adjust the prediction it received from the pGMV model before calculating how much to bid for an ad. My first job was to build an evaluation framework to see how different ways of estimating that factor would affect our business results.

The model that estimated the correction factor was small enough to train on my laptop. I ended up building a lightweight version of my training framework and running experiments alongside the machine learning team. This time I brought an AI agent into the workflow.

One of the machine learning engineers proposed a new estimator. With the agent’s help, we changed its loss function to penalize prediction errors according to what they cost the business. When we ran the evaluation again, we saw a clear improvement in the metric I’d built the framework to measure.

Agents are improving so quickly that I can imagine one handling everything from the first experiment to deployment.

The more of that work we delegate, the more important the **harness** becomes. The team decides what the agent can change and what counts as an improvement. If the agent recommends a model, we can trace that recommendation back to the experiments, see which customers might be worse off and decide whether to proceed.

**Even if an agent runs the entire process, we still own the model and the consequences of putting it into production.**
