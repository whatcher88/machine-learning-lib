# Why I keep building the same machine learning framework

When I started at PC Factory, part of my job was reporting which products our stores had run out of. A couple of years later, I was writing the software that decided where to send the inventory.

PC Factory is a retailer in Chile. It was my first job. I joined in 2013 as a business analyst, spent a lot of time in Excel and presented the numbers to management every week.

Eventually I got to work on the distribution problem for my thesis. We had about 5,000 products, 30 stores and a central warehouse. Every day we had to decide how many units of each product to send to each store.

I wrote a Java application that used a 14-day sales forecast and the inventory we had on hand to make those decisions. The allocation logic was a heuristic. We managed to reduce stockouts at critical stores without increasing the total inventory.

That last part matters. If you give me enough money to put more of everything in every store, I can probably reduce stockouts too.

After I left PC Factory in 2017, I spent a few months supporting the application from Berlin. Years later, after working at Cornershop and Uber, I went back as a consultant for a different assignment. This time I got to try to improve the algorithm I’d written for my thesis.

I knew a lot more about machine learning by then. I also had an interface to build, distribution logic to work on and a fairly tight schedule.

So, naturally, I decided to build a machine learning framework.

In my defense, I’d already started building pieces of it. I’d keep coming back to them at Galgo, at Mercado Libre and, more recently, while working with Claude on a way for coding agents to run experiments. The first piece came out of a much narrower problem we had at Cornershop.

## What do we need from you to deploy this?

I joined Cornershop in 2018. I worked on data pipelines and dashboards, and I built an offline churn model for the marketing team. By 2020 I was leading a small team that built an in-house fraud detection system to replace the third-party tools we’d been using.

Even within fraud, we had very different ways of making a decision. We trained models to spot abuse of promotions. We also built two internal tools for writing and evaluating fraud rules. Between them, those tools supported more than 2,000 rules.

I could sit down with another data scientist and explain how I’d approached a problem, how I’d built my features and what I’d tried. We shared quite a bit that way. But each of us had put together our own way of training models. Even when we used the same infrastructure, getting a piece of somebody else’s work to run in your project took some effort.

That variety became a very practical problem for the people doing deployments. We had a couple of neural networks running on TensorFlow Serving. Now we needed to deploy other kinds of models, and heuristics too.

If you’re deploying my trained model, the first thing you might ask me for is the model file. What do I hand you if my entire solution is a Python function and a few configuration values? The application still needs to call it and get an answer.

With the DataX team, we agreed on a fairly modest starting point. Everybody could keep working their own way. At least when a project came to us for deployment, we’d agree on what we expected to receive.

We created a separate repository for deployment and defined a standard entry point, a `main`, for each project. We had to describe what the project needed at startup. Was there a model binary? Was the behavior defined in configuration? Was there custom code that needed to travel with the artifact? We also had to agree on the operations the application could call to get a prediction, a score or a probability.

That’s where the idea of having two repositories came from. One side could change quite a bit as the data scientist worked through the problem. The other side needed a predictable way to load what came out of that work and use it.

I liked how little we had to agree on to get started. We could give people room to experiment and still agree on how to use the result. I started wondering how far back into the training process we could take that idea.

## What I borrowed from Uber

During the transition from Cornershop to Uber, there was a period when I worked with both teams. I went on to spend about a year and a half at Uber as a machine learning engineer working on fraud prevention for the grocery business.

That overlap was useful. I could see how the fraud team at Uber trained models and, while the details were fresh in my head, try some of those ideas in the Conductor pipeline I was working on at Cornershop.

What stuck with me was how much of an experiment I could understand by reading its configuration. I could follow it from the dataset and feature store through feature processing, the estimator, the trainer and calibration. A lot of the deployment settings were there too.

Take calibration. Say a model assigns a probability of 0.30 to a group of cases. How often does the event actually happen in that group? If you’re going to use those probabilities to make a decision, it matters whether the answer is 30% or 10%.

You can write the code to check that and fit a correction in a notebook. I’ve got no issue with that. What I liked about having calibration as an explicit step in a pipeline was that somebody reviewing the next model could see whether it was there, how it was configured and where it belonged in the sequence of operations. You didn’t need to know which person on the team usually took care of it.

That’s what I mean by *declarative*. Somebody has already written the code for a set of operations and defined how they fit together. For a particular experiment, you describe which ones you want to use and with what settings.

I learned this way of working at Uber. The part I had to figure out for myself was how much of it was worth bringing over to a much smaller team. Adding a declarative interface to my Conductor pipeline at Cornershop was my first attempt.

## Back to my thesis

Between Uber and Galgo, I took on the PC Factory rebuild. For my second attempt at the framework, I could borrow the configuration idea from Uber and the deployment approach we’d worked out with DataX. This time I had to make it useful to myself almost immediately.

The question from my thesis was still a good one. How many units should leave the warehouse for each store?

To answer it you have to know how often you replenish the store, what it already has, what’s available to send and how much you expect people to buy before you get another chance to deliver. Demand is the part where I wanted to try different models. There’s still a distribution decision to make once you have a forecast.

Here’s a deliberately small example of why I care about the distinction. I’ve made up the numbers and simplified the allocation rule.

Two stores are out of a product. The warehouse has one unit left. For this example we’ll send it to the store with the higher forecast. Suppose we could also know how many units customers at each store would ask for before the next delivery.

| Store | Customer demand | Original forecast | New forecast |
| --- | ---: | ---: | ---: |
| A | 1 | 3.0 | 0.4 |
| B | 0 | 0.2 | 0.6 |

The original forecast is pretty bad for store A. We’re off by two units there and by 0.2 at store B. Our mean absolute error is 1.1 units.

The new forecast brings that down to 0.6. It also sends the last unit to the wrong store.

I’ve given us a luxury in this example that we rarely have in practice. We know that somebody at store A wanted the product. If we’d shipped it to B, and all we had to go on afterwards were the sales records, we might see zero sales in both stores.

I wanted to be able to try different models quickly and follow a change all the way through to the shipment. If you gave me two forecasts and told me one had a lower error, my next question would be which stores got a different delivery.

That gave me a useful limit on what to build as a consultant. Every afternoon I spent making it easier to train a tenth model was an afternoon I couldn’t spend on the interface or the distribution logic. Would this piece of the framework save me time on the *next* model?

## What I mean by a workflow

There’s a question about PC Factory in the [design document for the current library](https://github.com/whatcher88/machine-learning-lib/blob/9195f485c9eeda6295b48b8ff93f41d698dc0132/docs/design.md#one-experiment) that’s a good example of how I think about this now.

> If we replace the first classifier and leave the other two models alone, does the final 14-day forecast improve?

The first classifier estimates whether a product will sell at a particular branch over the next 14 days. Its probability feeds into a calculation involving the other two models. At the end we have a forecast in units.

There are at least three places I might want to look at the result. Did the classifier get better at estimating the probability of a sale? Did the error in units go down after we ran the rest of the forecast? Would the distribution decision change?

For this experiment the proposal is to use the second question to choose a winner. The first helps us understand why something worked or didn’t. To answer the third, we’d have to go a step further and evaluate the allocation policy with the stock constraints in place.

That choice affects the design of something as basic as a row in the training dataset. Here’s a shortened version of the recipe in the proposal.

```yaml
dataset:
  key: [fecha, producto_id, sucursal_id]
  features: [precio_publico, last7d_cantidad_norm]
  label:
    condition: "next14d_cantidad > 0"
    horizon_days: 14
  context: [next14d_cantidad]
```

The date, product and branch identify a forecast. The classifier gets the price and a measure of recent sales. To train it we turn the number of units sold over the following 14 days into a yes or a no.

We’ve just thrown away the information we need to evaluate the final forecast.

So we keep the quantity as well, in `context`. It travels with the row and the evaluator can read it. The classifier never gets to use it as a feature.

Then there’s the date. Say our test period starts on October 1. Can we train on a forecast dated September 20?

It’s a September row, but its label uses sales from September 21 through October 4. On the morning of October 1 we don’t have the whole answer yet. September 16 is the last forecast date whose complete 14-day outcome falls before October, assuming sales arrive on time.

This is the kind of thing I’m happy to spend time on in a framework. Once we’ve worked out how to apply that rule at a time boundary, I’d like the same rule to hold when somebody runs four folds of cross-validation. I don’t want to depend on their remembering a conversation we had about September.

The pieces specific to the retailer stay in the project. The project supplies the code that takes the probability and runs the rest of the forecast. It supplies an evaluator that measures the error in units, including cases where the forecast was zero. The library handles which rows each step can use, runs the steps in order and records the results.

That’s how I can train a binary classifier and decide whether to keep it based on an error measured in units of a product. It’s also why a library that only made it easy to swap classifiers would have solved a fairly small part of my problem.

## At Galgo, I was hiring the people who would use it

I joined Galgo in February 2024 to build out the data science team. As Head of Data Science and Engineering, I led a group of 15 people across data engineering, data science and BI. Between us we were responsible for the company’s data lake as well as the models we put into production.

As a consultant I could get away with keeping a fair number of decisions in my head. That gets awkward when you’re hiring people and expecting them to pick up your work.

One of the first things I wanted to do was give the team a common way to train models. To be honest, at that point “a common way” meant pretty much the way I did it. I’d been through a couple of versions by then and I had opinions.

There’s an obvious risk in doing this when you’re the one hiring. The first time somebody has a good idea that doesn’t fit your framework, you get to find out whether you’ve made their job easier or given them an extra person to convince.

One design choice I’ve kept is to let the project own new components. In the current library, if you want to try a different way of processing a feature, you can write it in Python and try it directly in a notebook. Once you’re happy with it, you can register it in your project under a name that other people can use in a recipe. You don’t have to wait for a new release of the shared library.

I still prefer the declarative version when we’re reviewing experiments together. If a colleague tells me they want to try a different classifier, this is roughly the size of the change I’d like to read when the existing inputs work for both models.

```diff
 pipeline:
   estimator:
-    name: logistic_regression
-    parameters: {C: 1.0}
+    name: random_forest_classifier
+    parameters: {n_estimators: 300, min_samples_leaf: 2}
```

Of course, I can hide an extraordinary amount of bad Python behind a short name in a YAML file. The first time we introduce a component, somebody needs to read the code and check what it does. What I like is that the *next* review can start with the experiment.

At Galgo, it kind of worked. We moved faster, reviews got easier and we deployed several models. We used the two-repository approach again, with the deployment side consuming the artifact produced by training.

We also tried to build a feature store. Once you’re responsible for both the data lake and the models, the question of sharing work goes back another step. Suppose two people use a feature called “purchases in the last 30 days.” Do they agree on what counts as a purchase? Could they have calculated that value at the time of the prediction? A common training pipeline will happily train on two different answers.

There’s a similar question at the other end. When two people tell me they’ve deployed the same model, what did they check?

## Forty-five different decisions

In a [check we ran on the current library](https://github.com/whatcher88/machine-learning-lib/blob/9195f485c9eeda6295b48b8ff93f41d698dc0132/docs/checkpoint.md#review-checks-at-f6bec97), we took a fitted classifier and changed its decision cutoff from 0.30 to 0.50. This was a software check on 400 synthetic examples, separate from the work at Galgo.

Every probability stayed exactly the same. Forty-five decisions changed.

If I’d handed you the model and you’d checked that your service returned the same probabilities as my training code, you’d have had very good evidence that the probability endpoint was working. If your application called the endpoint that returned the decision, we could still have disagreed on 45 cases.

That distinction goes all the way back to the questions we were asking about `main` at Cornershop. Which operation will the application call? What behavior have we agreed to deliver?

After saving and reloading the pipeline with the new cutoff, all 400 decisions matched. That’s the other half of the check.

In the current implementation, a managed training run can keep the fitted pipeline together with the exact build of the project’s custom Python package. The package comes along as a wheel, the same format you install with pip. If a transformation changes in the project next week, we still have the code that went with this model.

It comes with some maintenance work. We need to know which Python environment can load that package, verify the files we’re about to use, and test the result somewhere that doesn’t happen to have a developer’s copy of the project lying around. One of the [release tests](https://github.com/whatcher88/machine-learning-lib/blob/9195f485c9eeda6295b48b8ff93f41d698dc0132/tests/releases/test_rehearsal.py) exercises the whole sequence locally, including a candidate that fails verification and a rollback to the earlier release.

I’d like the person doing a deployment to be able to answer those questions even if the person who trained the model is on vacation.

## Building it again, this time from the product side

In March 2026 I joined Mercado Libre in a Senior Staff Data & AI role, working on the bidder for Search Ads. A big part of my work is helping the machine learning team decide what to build and in what order. On one project, I got more directly involved in figuring out a solution for a relatively small model.

And there I was, building the framework again.

There’s a question I care about more now that I spend so much time on prioritization. If we give this idea another week, what do we expect to learn?

It’s a hard question to answer if all I can see is the model we ended up shipping. Maybe the team tried three other approaches and they all failed in the same place. Maybe someone had a promising result but we couldn’t get the inputs in time to make a prediction. I’d make different decisions about where to spend that week depending on which of those things happened.

That’s part of what interests me about the work I’m doing now with Claude on the agent interface for this library. I’d like a coding agent to be able to pick up a question, see what’s already been tried, make changes to the configuration and leave behind enough evidence for us to decide what to do next.

My preferred division of work is pretty simple to describe. I build the framework and define the rules. The agent changes the configuration.

The interesting part is finding out how many things I took for granted when I said “the rules.”

## What I’d actually give the agent

Take the distribution problem again. Suppose I ask an agent to find a better configuration for the first classifier.

If it comes back with a higher classification score, that’s a reasonable interpretation of what I asked. I’m the one who forgot to tell it that we care about the error in units at the end of the forecast.

Here’s a more useful assignment.

> Try to reduce the mean absolute error of the 14-day forecast by changing the first classifier. Keep the two downstream models fixed. Use the same product, branch and date combinations, including zero forecasts. Look at what we’ve tried already. Choose a candidate using validation data and save one test run for the end. If you need to change the evaluation to make the idea work, stop and explain why.

I’d also put as much of that as I can into the project itself. The leaderboard has a reference recipe and a version. We say which fields can change. For this question I’d allow the estimator to vary and keep the rest of the forecast and the scoring rules fixed.

The library checks what actually reached the evaluator. There’s a [test I particularly like](https://github.com/whatcher88/machine-learning-lib/blob/9195f485c9eeda6295b48b8ff93f41d698dc0132/tests/ranking/test_verification.py) where we keep the classifier’s labels exactly as they were and add one unit to the quantities in the evaluation context. The comparison check catches the change. If we’d only checked the binary labels we would have missed it.

The agent uses a set of [skills](https://github.com/whatcher88/machine-learning-lib/tree/9195f485c9eeda6295b48b8ff93f41d698dc0132/skills), written instructions for working with the same command-line tools I can use myself. It can inspect earlier experiments, find out which components are available, make a change to a child recipe and ask the library to show the full configuration after it applies the inherited settings. I can review that same configuration.

For a local experiment, I can give it six attempts, an hour in which to start them and one attempt that can score the test set. Failed attempts count. If it spends five runs exploring the validation results, it has one left to check the candidate it wants to bring back.

I have to pay attention to what fits inside an attempt. A search over ten configurations and four folds can train forty models in one run. And the built-in tuning task already scores its selected candidate on the test set. If I want several rounds of exploration, I need to start with validation-only tasks.

Those limits belong to the experiment. Giving an agent a new experiment ID every time it runs out of attempts would make for a fairly generous budget.

## What I hope to get back

If I give an agent a list of values to try and it runs a grid search, I’ve found a fairly elaborate way to run a grid search.

What interests me is what happens after an idea fails.

Imagine the agent improves the classifier’s probability estimates but makes the final forecast worse. I’d like it to look at where the error grew. Was it concentrated in a handful of branches? Did it happen mostly on products that rarely sell? Did the probabilities move across a threshold that sends a product down a different path in the rest of the forecast?

Those are different explanations. They suggest different experiments. A leaderboard can tell me that the baseline kept first place and be completely silent on which of those questions is worth asking.

That’s why the library also has a place to record findings. A finding can point to a baseline, a candidate and the tables behind a comparison. The results store calculates the measured difference. Whoever writes the finding, a person or an agent, contributes the interpretation and can suggest a follow-up.

I want to be able to come back a month later, disagree with the explanation and still use the work.

There’s a point where I’d want the agent to come back to me with a question. Suppose the agent finds that the forecast is particularly bad for products with several weeks of zero sales. Before I give it another hundred runs, I’d like to talk to somebody who knows what happened in those stores. Were the products available to buy?

This is where I find myself thinking about the reports I used to put together at PC Factory.

Back then I could tell you which stores had run out of stock and how much inventory we had across the company. A few years later, those same two numbers were how I could explain why the Java application had been useful. We’d brought stockouts down in critical stores without having to carry more inventory overall.

I can ask an agent to search for a configuration that lowers forecast error. Even if it wins by a mile, I’d still want to make one more comparison before recommending a change to the shipments.

I’d give the new system and my old Java heuristic the same warehouse inventory, the same store stock and the same delivery schedule. Then I’d pull out the shipments where they disagree and sit down with the people who plan the deliveries.

I’d start with the cases where there’s one unit left in the warehouse and the two systems want to send it to different stores.

And if we decided to try the new system in a few stores, I know which report I’d want to see every week.

The one I put together in my first job.
