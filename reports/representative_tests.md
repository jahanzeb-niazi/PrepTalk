# Representative input tests

Answer scorer: **Random Forest**. CV classifier: **TF-IDF + Linear SVM**. LLM: none (offline mode), so scores are the ML component only.

## 1. CV field classification and job recommendation (hand-written student CVs)

| CV | Closest dataset categories | Predicted top-3 | Skills found | Top recommended jobs |
|---|---|---|---|---|
| sample-cs-graduate | Information Technology or Engineering | Engineering (22%), Information Technology (17%), Agriculture (8%) | 30 | Python Developer; Artificial Intelligence Engineer; Python Developer (looking for local candidate |
| sample-web-developer | Information Technology or Engineering | Engineering (49%), Agriculture (7%), Digital Media (5%) | 21 | Senior Full-Stack Web Developer; Senior Fullstack Engineer; UI Developer (Full Time) |
| sample-business-graduate | Business Development, Sales, Digital Media or Public Relations | Digital Media (23%), Consultant (11%), Agriculture (9%) | 12 | Sr. Analyst, SEO; Sales And Marketing Intern; Senior Analyst, Data Science |

These CVs are short student CVs, unlike the long professional CVs the classifier was trained on, so its confidence is low here. The held-out test metrics in reports/cv_classifier_metrics.json measure it on in-distribution CVs.

## 2. Interview plan for a CS graduate applying to Junior Python Developer (offline mode)

| # | Type | Topic | Question |
|---|---|---|---|
| 1 | intro | Introduction | What attracted you to the Junior Python Developer role, and what do you think you would bring to the |
| 2 | technical | Software Testing | What is a test case and how do you write one? |
| 3 | cv | Your CV | Your CV mentions "Built a text classification pipeline for customer support tickets using Python, sc |
| 4 | technical | Web Development | How does a RESTful API work, and what are its key characteristics? |
| 5 | gap | Kubernetes | How does Kubernetes relate to what you already know, and how quickly could you become productive wit |
| 6 | situational | Role scenario | This role involves the need to testing, Git. What experience or skills would you draw on? |

## 3. Answer scoring across quality levels (ML component only, no LLM)

| Question | Answer quality | Score /10 | Scored by | SBERT cosine | Contradiction gate |
|---|---|---|---|---|---|
| Explain how a hash table works. | full | 8.7 | Random Forest | 0.78 | - |
| Explain how a hash table works. | partial | 7.0 | Random Forest | 0.49 | - |
| Explain how a hash table works. | wrong | 4.0 | Random Forest | 0.76 | capped |
| Explain how a hash table works. | off-topic | 0.3 | Random Forest | 0.00 | - |
| Explain the difference between stack and heap memory. | full | 9.4 | Random Forest | 0.83 | - |
| Explain the difference between stack and heap memory. | partial | 7.7 | Random Forest | 0.82 | - |
| Explain the difference between stack and heap memory. | wrong | 8.9 | Random Forest | 0.79 | - |
| Explain the difference between stack and heap memory. | off-topic | 0.0 | Random Forest | -0.01 | - |
| What is SQL injection, and how can it be prevented? | full | 9.2 | Random Forest | 0.80 | - |
| What is SQL injection, and how can it be prevented? | partial | 6.7 | Random Forest | 0.59 | - |
| What is SQL injection, and how can it be prevented? | wrong | 7.1 | Random Forest | 0.59 | - |
| What is SQL injection, and how can it be prevented? | off-topic | 0.2 | Random Forest | 0.00 | - |
| What is a load balancer, and why is it used in web applicati | full | 9.5 | Random Forest | 0.88 | - |
| What is a load balancer, and why is it used in web applicati | partial | 6.5 | Random Forest | 0.56 | - |
| What is a load balancer, and why is it used in web applicati | wrong | 4.0 | Random Forest | 0.76 | capped |
| What is a load balancer, and why is it used in web applicati | off-topic | 0.2 | Random Forest | 0.04 | - |

Full > partial > off-topic and full > wrong held for **4 of 4** questions. Factually *wrong* answers that use the right vocabulary are the hardest case for similarity-based scoring. Two trained signals (answer-type model and sentence-level contradiction) cap the score when both agree; when an LLM key is set, every wrong answer here also triggers the selective fact-check, which catches the ones the gate misses (see reports/wrong_answer_metrics.json).

## 4. Speech round trip (Edge-TTS voice -> Faster-Whisper base.en)

| TTS engine | Audio seconds | Whisper seconds (CPU) | Transcript | Word error rate |
|---|---|---|---|---|
| cache | 6.1 | 1.5 | a process has its own memory space, while threads inside the same process share memory. | 0% |

## 5. Voice analysis: fluent vs hesitant delivery of the same content (Pakistani voice Uzma)

| Answer | Confidence /100 | Pace (wpm) | Delay (s) | Long pauses | Fillers | Clarity | First tip |
|---|---|---|---|---|---|---|---|
| fluent | 86 | 191 | 0.0 | 0 | 0 | 93% | You spoke quickly (191 words/min). Slow down to about 130-150 so key points land. |
| hesitant (4 s delay, pauses, fillers) | 58 | 78 | 4.3 | 3 | 4 | 88% | Your pace was slow (78 words/min). Aim for 120-150; prepare your opening sentence for common questions. |

The confidence index uses hand-set weights (not a trained model). Accent is not scored.
