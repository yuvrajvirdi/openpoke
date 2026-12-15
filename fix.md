# Fixing agent overload in OpenPoke

**TL;DR:** 

OpenPoke currently remembers all the execution agent it makes, and it shows all of them to the orchestration agent every message exchange. That's where the overload occurs. Fixed it by showing the best 12 agents only, found by a combined searching key words, semantic search, and recency search + ranking. 

## The issue

If you text "did alive reply?", the main agent will read a list of every single agent you've ever had. So 500 agents means 500 names it has to read, every single time. 

Here are the files responsible for this overlook:

- `server/agents/interaction_agent/agent.py`: Places the whole agent roster in every look up
- `server/agents/interaction_agent/tools.py`: New spelling of a name makes a new agent
- `server/services/execution/roster.py`: Names are only saved, nothing else to go off of

## The fix

The fix is to show fewer agents

1. **Shortlist.** Each message gets the best 12 agents
2. **`find_agents`.** A new tool to search everyone else if the right one isn't in the 12
3. **Descriptions.** Agents now have a short description (their first job), not just a name. This allows for better context
4. **Fewer duplicates.** "email to alice!" goes to "Email to Alice" instead of making a second one. C++ and C# still count as different though since they are different entities. 

## How it picks the 12

It conducts a three searches vote:

| Search | What it's good at |
|---|---|
| Same words | "q3 budget" matches to Q3 Budget Analysis |
| Same meaning | "teeth cleaned" matches to  Dentist Appointment |
| What we were just talking about | "did she reply?" matches to Email to Alice |

The higher an agent ranks in a search, the more points it gets - `1 / (3 + rank)`. Added up, the top 12 win. I guess the proper terminology for something like this would "hybrid retrieval with reciprocal rank fusion" (BM25 for words, embeddings for meaning).

Didn't use just semantic search because "did she reply" has no corresponding meanign to search for, which is why the conversation is needed

If embeddings fail at the 2nd step, it keeps going without them as seen in this section: `server/services/execution/selection.py`

## Methods I tested against

Here are some other approaches tried. I like quanitifying my approache, so this table clearly shows our method is the most efficient at solving the overload. I included some neat metrics that most that can represent overload. 

| Approach | Percentage of right agent on list | Agents shown | Tokens per request | Cost per 1,000 requests | Time to choose |
|---|---|---|---|---|---|
| Original: show everyone | 100% | 500 | 13,939 | $30.48 | 0 ms |
| Archive after 30 days | 91% | 385 | 11,758 | $26.12 | 0.2 ms |
| Group similar agents | 38% | 28 | 5,045 | $12.69 | 354 ms |
| Most recently used | 24% | 12 | 5,144 | $12.89 | 0.1 ms |
| Word matching | 58% | 7 | 4,849 | $12.30 | 2 ms |
| Search by meaning | 78% | 12 | 5,147 | $12.89 | 357 ms |
| Meaning + conversation in one search | 53% | 12 | 5,149 | $12.90 | 357 ms |
| **Mine** | **98%** | **12** | **5,171** | **$12.94** | **362 ms** |

## Does the model actually pick better?

Being on the list is one thing, getting picked is another. So i ran the real prompts through real models: 51 requests, original vs mine.

The right agent on the list doesn't mean the model will actualy pick the right agent, so I stress-tested this system through a series of real prompts with real models (Haiku, Sonnet 5.5) and compared the original system vs. mine. 

"Bad picks" means the model didn't choose correctly or made a duplicate

| Model | Agents | Tokens: original → mine | Cost per 1,000: original → mine | Bad picks: original → mine |
|---|---|---|---|---|
| Haiku 5.5 | 30 | 5,242 → 5,605 | $0.74 → $0.76 | 2 → 3 |
| Haiku 5.5 | 200 | 8,736 → 5,678 | $1.10 → $0.76 | 5 → 3 |
| Haiku 5.5 | 1,000 | 22,343 → 5,788 | $2.46 → $0.78 | 7 → 2 |
| Sonnet 5.5 | 500 | 14,007 → 5,662 | $30.65 → $13.84 | 2 → 0 |

That's agent overload right there: on haiku, the original goes from 2 bad picks to 7 as agents pile up. Mine stays at 2 or 3. 

You can see the overload happening right in front of your eyes. Original system goes from 2 bad picks to 7 as agents begin to increase. Mine stays at 2/3.

## Not claiming the following:

- **Fewer bad picks isn't proven** The best result (7 → 2) has p = 0.06, so it's close, but could still be luck. Futher long term testing in a real deployed environment with real users would be needed. The token and cost savings are *pretty* solid. 
- **Under about 30 agents it doesn't help** It's slightly more tokens, because of the new tool and instructions. This can further be expanded on by showing the entire list for when we have <30 agents, and its >=30 we use my approach. This is a common approach used by many systems (RAG systems commonly tell us to bake things into the prompt if our data is small, and to only use RAG if we have a larger dataset)
- **The test prompts are test prompts** Real people and messages are much messier 
- **It still misses stuff.** So the test case "did my language teacher send anything new?" doesn't put the spanish class agent on the list. Sonnet 5.5 found it with `find_agents`, Haiku 5.5 made a duplicate. 

## Stuff that I got wrong along the way

- **My first test was too easy** Every conversation had one topic, so "meaning + conversation in one search" scored 98%. I added unrelated topics like a real chat and it dropped to 51%, so i needed to adjust by adding further steps. 
- **I thought recent use would solve "did she reply?"** It doesn't, the conversation does. Recent use only fills empty spots now. Like the blog mentions, further expansive could be using a real user's email as a truth-telling system

## Running it locally

```bash
pip install -r requirements-dev.txt
python -m pytest                  # 30 tests, no keys needed
python -m evals.run_retrieval     # the approach table, no keys needed
python -m evals.overload          # the model results, from saved runs
```

These commands call real models, so they need an openrouter key and cost money. You only realy need $5 USD to test valid evals like I how did, but here are the commands:

```bash
python -m evals.run_routing --budget 3 --name my_run
python -m evals.run_timing --replies 10
```

Settings are in `.env.example`: `OPENPOKE_ROSTER_PROMPT_LIMIT` (default 12) and `OPENPOKE_EMBEDDING_MODEL` (`off` = words only).

## Other flags in the code I'd look into

I fixed something that was critical to managing the agent overload:

- **The agent roster could wipe itself** It emptied the file before locking it, so one failed save lost every agent. It now writes a temp file and swaps it in

## Flagged, not fixed

I left these alone on purpose. They are separate issues from agent overload, and solving them and having their efficiencies kicked in would make it harder to tell what actually helped the agent overload issue. I reproduced every one except the first, which comes from reading the code. The code below is how I'd fix them

### I'd look into these first

**1. Nothing in the code stops an email from sending without your permission** 

The prompt tells the agent to wait for a yes, but the code never checks. The agent also reads your inbox, so a sketchy email could try to talk it into sending something. In a world where scam emails are regular things, this isn't ok.

File: `server/agents/execution_agent/tools/gmail.py`. Forward and reply need the same check.

```python
def gmail_execute_draft(draft_id):
    if not approvals.user_approved(draft_id):  # only the user can set this, never the model
        return {"error": "The user hasn't approved this draft yet."}
```

**2. There's no login, and it's exposed to your entire wifi network.** 

The server listens on every network by default and lets any website call it. I read the chat history with no password. Of course this is a local test, but if you're looking to use this I'd change this immediately with proper auth and maybe even post-quantum encryption of data in rest and transit if we're deploying this onto something.

File: `server/config.py`. 

```python
server_host = os.getenv("OPENPOKE_HOST", "127.0.0.1")
cors_allow_origins_raw = os.getenv("OPENPOKE_CORS_ALLOW_ORIGINS", "http://localhost:3000")
```

**3. Some agents share memory** 

"C++ Project" and "C# Project" save to the same file, so one reads the other's history. This isn't the best and we could run into issues. Each agent' history is saved to a file named after the agent, so when we consdier the C++ and C# agents, their symbols get replaced as a dash in the log file. We can fix this by adding a proper hash of the real name to the filename itself.

File: `server/services/execution/log_store.py`. 

```python
file_id = hashlib.sha256(agent_key(name).encode()).hexdigest()[:8]
path = base_dir / f"{_slugify(name)}-{file_id}.log"
```

**4. It can miss important emails for good** 

If the model is down when an email comes in, the email still gets marked as seen, so it's never checked again.

File: `server/services/gmail/importance_watcher.py`. "

Not important" and "couldn't check" look the same right now, so the classifier has to raise an error when it fails.

```python
try:
    summary = await classify_email_importance(email)
except ClassificationError:
    continue  # not marked as seen, so the next check tries again
processed_ids.append(email.id)
```

**5. One failed reminder is gone forever** 

If a one-time reminder hits an error, its next run gets cleared and it never retries. It still says "active" too. Can fix this by retrying it a few times, 5 minutes apart, and if it still fails, marking it as failed and telling you it didn't go through

File: `server/services/trigger_scheduler.py`

```python
if attempts < 3:
    service.retry_at(trigger.id, now + timedelta(minutes=5))
else:
    tell_user(f"I couldn't run your reminder: {trigger.payload}")
```

### Makes it slow, expensive or confusing

**6. `wait` doesn't end the turn** 

The model says "wait", the code asks it again, and it says "wait" again. A model that always waits gets called 8 times, then it errors. I first saw it after just saying "hi". Can fix this by ending the turn as soon as the model calls `wait`, instead of asking it again

File: `server/agents/interaction_agent/runtime.py`

```python
if parsed_tool_calls[-1].name == "wait":
    break
```

**7. Summaries lose dates** 

The summarizer is told to turn "tomorrow" into a real date, but it never sees when the message was sent. We can fix this by putting each message's time next to it, so the summarizer knows what "tomorrow" actually means in a date format

File: `server/services/conversation/summarization/prompt_builder.py`

```python
lines.append(f"[{index}] ({entry.timestamp}) {label}: {payload}")
```

**8. The same exeuction agent can run two jobs at once** 

Two jobs for one exeuction agent can read and write the same history at the same time, so they can encounter scenatios like replying to the same email twice. We can fix this with a lock per agent, so different executions agents still run in parallel, and a configurable cap on total agents running at once, so a burst doesn't hit rate limits

File: `server/agents/execution_agent/batch_manager.py`

```python
async with agent_lock(agent_name), running_agents:  # running_agents = asyncio.Semaphore(settings.max_running_agents)
    result = await asyncio.wait_for(runtime.execute(instructions), timeout=self.timeout_seconds)
```

**9. Gmail calls freeze the whole server.** 

The email checker waits on Gmail in a way that blocks everything else. A half second Gmail call froze the app for half a second. We can fix this by running the Gmail call on its own thread, so the rest of the server keeps going while it waits

File: `server/services/gmail/importance_watcher.py`

```python
raw_result = await asyncio.to_thread(execute_gmail_tool, "GMAIL_FETCH_EMAILS", user_id, arguments=arguments)
```