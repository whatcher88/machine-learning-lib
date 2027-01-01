# Why I keep building the same machine learning framework

I’ve built the same machine learning framework at almost every place I’ve worked. The companies were different and so were the problems. I never reused the code. I still ended up in the same place each time.

For years I called it a framework for training models. I now think the better word is *harness*.

A harness is everything around a model that stays the same while the ideas change. Mine has a fixed workflow, so every model goes through the same steps from the dataset to production. It has a declarative way to run that workflow, so an experiment is a few lines of configuration and nobody rewrites the training code. And it has one way to judge the result: the same data held back, the same metric, the same rules for comparing two runs.

I built those pieces for people. I wanted a team to try ideas quickly and put models in production the same way every time. They matter more now that coding agents can run experiments. An agent that works inside the harness can try whatever it wants, and I can still understand what it did.

I didn’t design the harness in one go. I collected it over more than ten years, one problem at a time. This is where each piece came from.

![The harness drawn as an outer frame that fixes the held-back data, the metric, the rules and the budget. Inside it, a configuration file drives one workflow from data to evaluation. An agent or a person changes only the configuration](assets/ml-framework-article/fig-0-harness.png)

## PC Factory, 2013: a heuristic and an evaluation

PC Factory is a retailer in Chile, and it was my first job. I joined in 2013 as a business analyst. I like numbers, and my work was helping the commercial team understand the business and plan, mostly with SQL and reports.

I also needed a thesis topic, so I went looking for one inside the company. I found it in distribution. We had about 5,000 products, 30 stores and a central warehouse, and every day somebody had to decide how many units of each product to send to each store.

I’m an industrial engineer. At university they taught us some programming, in Java, R and MATLAB, but I wasn’t a big fan of it back then. That came with the years. I knew the standard machine learning models too, but as concepts, and I had never built one. It was also 2013, and the libraries I’d reach for today, like CatBoost, didn’t exist yet.

So my first attempt at solving a business problem with data was a heuristic. I wrote it in Java, because that was the only language I was reasonably familiar with. It made those decisions from a 14-day sales forecast and the inventory on hand.

The heuristic wasn’t the important part. The evaluation was. We could show fewer stockouts in the critical stores without carrying more inventory. The second half of that sentence matters. Give me enough money to put more of everything in every store, and I can reduce stockouts too.

After that I moved to Berlin and spent a year going deeper. I already knew a little machine learning. I wanted to learn Python properly, and to understand neural networks and everything that was being built around TensorFlow at the time.

**What went into the harness:** decide how you’ll judge the result before you build anything.

## Cornershop: everybody trained their own way

I joined Cornershop in 2018 as a data scientist. Two of us started together. Because of all the SQL and reporting I’d done before, I ended up leading the data pipelines and BI for about a year and a half, while my colleague focused on machine learning. The one model I built in that time was an offline churn model for the marketing team.

That changed with a wave of chargeback fraud in Mexico. We had a third-party tool for it, and it wasn’t good enough. I moved to machine learning full time, and by 2020 I was leading a small team that was building the replacement. It had to work in every country we operated in.

Chargebacks were the main problem. We split the users into new, intermediate and old, by how many orders they had and how long ago the first one was, and we trained a model for each group. With old users the problem was mostly account takeovers. Whatever the route, it ended in a chargeback or a dispute. We also worked on promotion abuse and shopper abuse, where there had never been a third party to depend on.

It was the first time I had to put a model into production online. The heuristic had run as a batch. These were tabular models with a lot of features, and there was always the risk of leakage, which is training on information the model won’t have at the moment it makes a prediction. The way to manage that was to control the whole pipeline from end to end, starting with how the dataset is built.

That’s when I noticed everyone was doing it differently. The neural networks behind dispatch and recommendations ran on TensorFlow and had their own path to production. For anyone using another kind of model, there was no agreed workflow and no standard way to get it into production.

Three models also meant a lot of iteration. We tried new features and changed the dataset. A model would do well in one country and badly in another. Did we need one global model, or one per country? More segments, or one big model?

Every one of those questions meant code changes. A new preprocessing step or a new way to sample the data, and I was editing the training code again. The hard part of machine learning is experimenting quickly, and I was spending my time writing code.

So I built a small framework for my own project. It gave all three models the same steps, with as little as possible to change between experiments. It wasn’t declarative yet. It was just a proper way to train my models. It also made us settle a question we’d been skipping. What are we trying to minimize? The model’s loss, a metric on held-out data, or a number the business cares about?

**What went into the harness:** one workflow, with the same steps in the same order for every model.

## Cornershop: training is only half of it

A trained model still has to answer requests.

We didn’t have a formal feature store, so we had to coordinate with the backend team to send us a JSON payload in the shape we needed. On our side, the first step was what we called an adapter: a function that turns the payload into the pandas DataFrame the pipeline expects. Each model had its own.

Deployment had the same problem as training. TensorFlow Serving belonged to one team, and every other team owned its own mechanism. With help from the data engineering team, who were working on infrastructure too, we built a second repository for deployment. You sent it an artifact with the model binary, the requirements and the code, and it built an endpoint that any team could use. We wanted one central way to deploy, as easy as possible for everybody.

That’s where the idea of two repositories comes from. One side changes constantly while somebody works on a problem. The other side needs a predictable way to load what comes out and serve it.

**What went into the harness:** the workflow doesn’t end at the trained model. It ends at the request.

## Uber: experiments as configuration

During the move from Cornershop to Uber I worked with both teams for a while, on models at Uber and on improving the ones we had at Cornershop. I then spent about a year and a half at Uber as a machine learning engineer on fraud prevention for the grocery business.

What stuck with me was how fast they moved. Experiments were declared in configuration, and everyone kept to the same framework. That restricts what you can do, because everybody has to follow the same thing, and they accepted it. The models were big, with a lot of features. You need one clear place for everything that goes into the training pipeline, or nobody can follow it.

That’s what I mean by *declarative*. Somebody has already written the code for a set of operations and defined how they fit together. For a particular experiment, you say which ones you want and with what settings.

![A short base recipe on the left and an experiment on the right that changes only the estimator lines](assets/ml-framework-article/fig-2-declarative.png)

A change like that takes a minute to review. Two runs differ in one known way, so comparing them means something. All the questions that had cost me code at Cornershop, a new feature, a different sample, one model per country, become a few lines each.

Once I’d seen it work, I rebuilt my own small framework that way. It’s been declarative ever since.

**What went into the harness:** an experiment is configuration. The code that trains is written once.

## PC Factory again: three models and one forecast

Years later I went back to PC Factory as a consultant, to replace what I’d built for my thesis. This time the idea was to rebuild all of it: the data pipelines, the forecast, the allocation logic and a web application where the planners generate and review each day’s suggestion.

So, naturally, I also built a machine learning framework.

The forecast became a funnel of three models. The first estimates whether a product will sell at a store in the next 14 days. If it probably will, the second estimates how many units, as a small number. For the products that sell more, a third predicts the quantity.

The forecast feeds the allocation. The system simulates each store’s inventory day by day, works out how much each product needs to last until the next truck, and hands out the warehouse stock one unit at a time to whichever store is furthest from its target.

Three models with the same inputs, and each one needed the same things. Build the dataset, split it by time, train, tune, check. This is where the framework paid for itself, and where the idea of a *task* became important to me.

With a small model that trains quickly, you rarely want to just train. You want to understand how the model behaves. Cross-validation tells you how stable the result is. Learning curves tell you whether more data would help. Curves over time tell you how much history is worth using. Then there’s tuning, feature selection, and a check for drift between the training data and what the model sees today. Each of those is a task, and all of them run from the same configuration.

Evaluation was the other half. A better first model doesn’t mean a better forecast. If the first model wrongly rules a product out, the other two never see it. So what I judge is the forecast at the end, in units, against what was actually sold.

We also had something to compare against. The old application’s suggestions had been kept, along with the forecast it had made at the time. For the same product, store and date, I could put the old forecast, the new one and the real sales side by side, together with the days the store had been out of stock.

**What went into the harness:** tasks, because training is one of several things you run on the same workflow. And a result judged where the business feels it.

## Galgo: building the area

I joined Galgo in February 2024 as head of data science. The job was to create the area.

There were models in production already, mostly linear and logistic regressions written directly into the code. We wanted more robust models, some answering online and some running in batch. I knew we’d be working on a lot of things at once.

So I took a risk and spent the first stretch building the layers again: the framework for training, and the second repository so that deploying a model would be completely standard. I wanted a common framework partly to keep some control over what we shipped, and partly so we could experiment faster. I think it was a good decision.

The serving path looked a lot like Cornershop’s. To keep it simple, the engineering team sent us JSON with a lot of information in it. Each model had its own adapter layer, which turned that JSON into a DataFrame with one row. From there the pipeline ran. Some models had a calibration step. A post-processing step turned the probability into a decision, and we sent the decision back to the engineering team.

The new piece was a feature store. A lot of the features we wanted were daily features and aggregates that couldn’t be calculated from the backend, and the engineering team wasn’t going to put in the effort to send them. They were slow features, updated once a day. So we ran ETLs at night and saved the results in S3, heavily partitioned, so that we could look a value up by key. The adapters in our endpoints read from there when a request needed one. That gave our models more features without depending on another team.

We also worked on fraud at Galgo, and that brought a second kind of slow feature. At Cornershop the graph features, which describe the network around a user, had arrived in the payload. At Galgo they couldn’t, because we were the ones who had built the graph database, and we updated it once a day. So we wrote a connector from the feature store to the graph and plugged it into the API, and the models could use a user’s network as features.

Both cases carry the same obligation. A feature computed online, when a request comes in, and the same feature computed offline, for training, have to be the same thing. That holds for aggregations and for graph features alike, and it’s one more place where you need control of the whole path.

At Galgo, calibration and the decision step lived outside the pipeline, and most of the time they were saved as their own artifacts. I think that’s right. The data shifts, and you may want to recalibrate every few days without retraining anything. A threshold is a business decision, and it can change while the model stays the same. In my current library I moved both inside the pipeline. I’m going to move them back out.

![Two lanes, training and serving, that share the same saved features and model. On the serving lane a JSON request goes through an adapter, and calibration and the decision are separate artifacts](assets/ml-framework-article/fig-1-workflow.png)

**What went into the harness:** a serving path with the same shape for every model: adapter, pipeline, calibration, decision. And features that mean the same thing online and offline.

## Mercado Libre: the first time an agent changed the configuration

In March 2026 I joined Mercado Libre, working on the bidder for Search Ads. I’m on the product side now.

Inside the bid there’s a factor that comes from a model, and the idea was to improve the score it produces. The team was trying different approaches, and I wanted to help. Because I was in product, I started with evaluation. I built an evaluation framework so that the data scientists and I would share one way of judging a candidate.

Then I built the rest of the framework again, to help them iterate and find candidates. These were small models, so I didn’t need much CPU or GPU.

It was built on the same ideas, with one addition. I didn’t want to be the person changing the configuration, so I added an interface for agents. Through experiments, an agent could train models, change the settings and register a new component when it needed one. All of them competed on the same leaderboard. After each run the agent left feedback: what it had tried and what it had learned. The next iteration could reuse it.

The leaderboard is the important part. When all the agents are working on the same board, you have to define it. Which metric decides? Which secondary metric do we look at as well? What rules does a run have to follow? And what does a model need to be, and which tests does it need to pass, before it counts as a candidate at all?

![The agent's loop in six steps around a fixed centre: read what is known, propose one change, edit the recipe, validate, run, then compare and write it down](assets/ml-framework-article/fig-3-agent-loop.png)

We used those notes to build the roadmap too. They made it easier to prioritize, because we could see which ideas were worth another week.

It worked. It wasn’t perfect. One of the ideas came from a data scientist, and the agent was able to turn it into a loss function that suited what we were trying to minimize, which was the business metric and not necessarily the model’s own loss. That’s where we wanted to see the impact.

**What went into the harness:** an interface for agents, and a record of what each one tried.

## The harness

Put those pieces next to each other and they’re one thing.

The workflow is what makes two models comparable at all. If each one is built a different way, there’s nothing to hold still.

The configuration is what makes an experiment small enough to read. I can look at a few lines and know what was tried.

The evaluation is what makes a result mean something. The same rows held back, the same metric, the same rules.

Take one away and the others stop working. A fixed evaluation is useless if the training code changes underneath it. A configuration file tells you nothing if the steps behind it aren’t the same every time. That’s why I keep ending up with all three, and why I think of them as a single harness and not a list of features.

Agents are going to keep getting better. I see two options. We can let them do whatever they want, or we can build a harness around them so that we at least understand what’s going on.

![Two panels. With no harness everything is open, nothing is fixed and the results cannot be compared. With a harness the recipe and new components are open, the workflow, data, metric, rules and budget are fixed, and every run lands on one leaderboard](assets/ml-framework-article/fig-4-harness.png)

A harness says what is open and what is fixed.

**Open:** the configuration, and new components. If an agent wants a model or a transformation that doesn’t exist yet, it can write one and register it under a name. I want this side to be as flexible as possible.

**Fixed:** the workflow, the evaluation and the way the agent interacts with the system. The held-back data, the metric and the rules for comparing two runs don’t change because an experiment would like them to. Neither does the budget: how many attempts, and how long each one may take.

The leaderboard is where those fixed rules live, so it’s worth being precise about it.

![A run from any agent or person has to pass four checks: scored on the same held-back rows, changed only what was allowed, finished inside the budget, and passed the tests you set. A run that passes is ranked by the primary metric with ties broken by a secondary metric. A run that fails is left off with the reason recorded](assets/ml-framework-article/fig-5-leaderboard.png)

It starts with the metric that decides, and which direction is better. Then a secondary metric, to break ties and to catch a candidate that wins on the first number and gets worse somewhere else. Then the rows: which ones a candidate may use to choose its settings, and which ones are held back to score it. Every candidate is scored on exactly the same held-back rows.

After that come the rules for getting on the board. A reference model that everything is compared against. The list of things a candidate may change. A budget for each agent, where a failed attempt still counts. And the tests a model has to pass before it’s a candidate at all. A run that breaks one of these still exists, and I can still look at it. It just doesn’t get a rank, and the board records why.

With that in place, several agents can work on the same problem at once and their results still mean the same thing.

What I get back is something I can read. For the best iteration, the configuration tells me how it was set up, which model was used and with which parameters. For the ones that failed, the notes tell me why. The agent follows our rules, and inside them it’s free.

None of this is about distrust. It’s how careful experiments have always worked: you decide how you’ll measure before you look at the result. That was the lesson of the heuristic in 2013, and it’s the same lesson now. People need that discipline too. An agent needs it written down.

The better agents get, the more this matters. A stronger agent tries more ideas in less time. Without fixed rules, that’s more results I can’t compare. With them, it’s more results I can use.

## machine-learning-lib

During my parental leave I worked on some personal projects. I had the same challenge again: I needed to train a few models, and I caught myself starting the same framework one more time.

So I said no. This time I’d take all of these ideas and put them in one place. That’s [machine-learning-lib](https://github.com/whatcher88/machine-learning-lib).

It has the pieces from this story. A model is described in a recipe, a YAML file that names the dataset, the held-back rows, the features, the estimator, the calibration, the decision step and the metrics. A second recipe can inherit from the first and change a few lines. The same recipe runs as different tasks: train, evaluate, cross-validation, tuning, validation curves, learning curves, curves over time, feature selection and a drift check.

A project registers its own components under a name, whether that’s an estimator, a preprocessor or a metric, and from then on anyone can use that name in a recipe. Every run is recorded with its full configuration, its metrics and its model, so I can find it again by its ID and replay it.

Leaderboards, budgets and notes are part of it too. So is a set of skills, which are written instructions that let a coding agent plan an experiment, run it, compare it with a baseline and report what it found. The agent uses the same command line I do.

It isn’t finished. It covers classification and regression on tabular data. It has no adapters for request payloads yet. Calibration and the decision step are still saved inside the pipeline. Those are next.

I don’t expect it to become a library that other people install. It may only ever serve my own projects. It doesn’t try to replace the libraries we already have, either. scikit-learn, CatBoost, LightGBM, XGBoost, PyTorch and Optuna do the modelling. What the repository adds is the standard workflow around them, and the harness.

If the idea is useful to you, you don’t need my code. Start with the evaluation. Pick the rows you hold back and the number that decides, and write them down where nobody can change them by accident. Then write down your steps, in order, and make each one something you can name in a file. Only then hand the file to an agent.

Agents will get better at coming up with ideas. I’d like to stay able to read what they did.
