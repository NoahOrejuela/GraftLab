# Why our sysadmin and security edit to a 9B failed

December 2026 · Qwen3.5-9B · **Status: failed its pass marks, do not use it as an improved model**

## The question

After [the arithmetic result](arithmetic-0.8b.md) the next step looked obvious. If editing weights can make a 0.8B model add like a 9B, can turning a few hundred neurons up or down make the 9B better at system administration and network security?

## The short answer

No. On 2,285 held-out questions the original got 1,908 right and the edited model got 1,907. The edit looked good on the practice questions we used to choose it, and that gain was gone the moment it met questions it had not been tuned on.

## What we did

We wrote the pass marks down before making any edit. The main one asked for at least 2 points more right answers on 1,340 questions from sources the edit had never seen, with a 95% interval above zero.

We ranked 196,608 MLP neurons in layers 16 to 31 by how much each one helped or hurt on practice questions, then tried three edits: changing how strongly 64 neurons fire, refitting the weights of those same 64, and changing how strongly 256 neurons fire. The last one did best, and at 1.5 times its tuned strength it went from 367 to 375 right out of 450. That was the version we froze and tested. It turns 138 neurons up and 118 down, and every other weight stays as it was.

| Held-out questions | Original | Edited | Difference in points, 95% interval |
|---|---|---|---|
| **Sources never used in building (1,340)** | 85.0% | 84.5% | -0.5 [-1.8, 0.7] |
| Sysadmin (609) | 81.3% | 81.6% | 0.3 [-1.5, 2.1] |
| Network (580) | 77.6% | 77.9% | 0.3 [-2.1, 2.6] |
| Security (1,096) | 87.9% | 87.4% | -0.5 [-1.6, 0.7] |
| **All three (2,285)** | **83.5%** | **83.5%** | 0.0 [-1.0, 0.9] |
| General knowledge (451) | 81.2% | 79.4% | -1.8 [-4.4, 1.1] |

We also had both models write answers to 24 real Stack Exchange questions and compared them with the labels hidden. The edited model was better on 5, the original on 4, and 15 were about equal. The judge was Claude, in a single pass, so treat that as a rough check.

## Why it failed

**The practice gain was mostly noise.** This part the data shows well. A gain of 8 out of 450 sounds like progress, but underneath it the edit fixed 13 answers and broke 5, a split that chance alone can produce. We had also picked it as the best of several versions, and picking the best of several noisy scores makes the winner look better than it is. On the held-out questions the edit fixed 64 answers and broke 65. That is not a skill being improved, that is a coin being flipped.

**It was not just unfamiliar questions.** The easy excuse would be that the test sources were too different. But on the 945 held-out questions from the same sources we practiced on, the edit went from 769 to 775, fixing 29 and breaking 23. There was no clear gain there to carry over in the first place.

**Turning a neuron up does not teach it anything.** This is our best explanation, and it is still an inference and not something we have proven. Changing how strongly a neuron fires can only make more or less of what the model already holds. If the model never learned which port a service uses, there is no volume knob for that. Three things point in this direction:

- Of the 377 questions the original got wrong, the edited model still got 313 wrong, and on 291 of those it gave the very same wrong letter.
- Letting the original reason briefly before answering did not help, 75 right out of 96 against 76 when it answered at once. If the knowledge were there and only hard to reach, we would expect some gain. We did not try its full thinking mode.
- When we handed the original the question set's own explanation, it went from 280 to 322 right out of 334. This is a best case, since those explanations were written for those questions and often all but state the answer, but it does show the model can use the right fact when it has it.

**Facts are not like sums.** Arithmetic is a small set of rules, and a script can write as many correct lessons as we want. We taught the 0.8B on 31,813 of them and let the training touch most of its weight matrices. Here we had a pool of 1,190 practice questions, 45 tuning steps and 256 neurons, for a field made of thousands of separate facts where knowing one tells you little about the next. The two experiments differ in model, method and subject, so this is not a controlled comparison, but it is the difference we would look at first.

## Could it just look things up?

If the model is missing facts, why not hand it the facts? We built a library of 684,000 passages from Wikipedia, the Arch wiki, Linux manuals, internet standards and more, and put the best two passages above each question. It made the model worse, 352 right out of 450 against 367 without. In the wrong answers we read, the passages were on topic but did not hold the fact being asked for. Kubernetes, OWASP, ATT&CK and Cisco documentation were all missing. Retrieval is only as good as the library behind it, and ours was not good enough.

## The counterargument

It is fair to say we did not try hard enough. This was one model, one seed, half of its layers and at most 256 neurons. All of the sysadmin questions were in Chinese, because we found no good English set, and every score comes from a one letter answer with thinking off. We also skipped the control on random neurons, since there was no gain left to compare it with. None of this shows that a larger edit or real training cannot work. What it shows is that this edit did not.

## Conclusion

A failed edit is still worth writing down. The practice score said yes, the held-out score said no, and if we had stopped at the first one we would be publishing a model that does nothing. Next time the practice set has to be bigger, since 450 questions cannot tell a gain of 8 from luck, and the method has to be one that can add knowledge: training on real documentation, or a better library to look things up in. Surgery can change what a model does with what it knows, it is not a replacement for knowing it.

## Question sets

[CyberMetric](https://huggingface.co/datasets/RISys-Lab/Benchmarks_CyberSec_CyberMetrics), [SecQA](https://huggingface.co/datasets/zefang-liu/secqa), [SecEval](https://huggingface.co/datasets/RISys-Lab/Benchmarks_CyberSec_SecEval), [NetEval](https://huggingface.co/datasets/NASP/neteval-exam), [CCNA](https://huggingface.co/datasets/Elfsong/Cisco_CCNA), [OpsEval](https://huggingface.co/datasets/Junetheriver/OpsEval), [DevOps-Eval](https://huggingface.co/datasets/codefuse-ai/CodeFuse-DevOps-Eval), [MMLU](https://huggingface.co/datasets/cais/mmlu) and [Stack Exchange answers](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences). The scripts and per-question scores are not in this repository.
