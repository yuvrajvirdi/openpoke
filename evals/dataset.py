"""Synthetic benchmark: a busy personal assistant with hundreds of agents.

Everything here is made up. Each hand-written agent has requests that should reach it,
and filler agents (including same-name lookalikes) make up the rest of the roster.

Categories
  direct      the message names the person or topic
  paraphrase  the message means the same thing in different words
  followup    "did she reply?" - only the conversation says who is meant
  ambiguous   several agents share the name; a detail picks the right one
  dormant     the right agent has not been used for 30-90 days
  new         no agent fits, so a new one should be created
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

NOW = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
SEED = 7
SPLIT_SEED = 4


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    split: str
    message: str
    expected: Optional[str]
    transcript: Tuple[Tuple[str, str], ...] = ()
    recent_agents: Tuple[str, ...] = ()  # agents the transcript talks about, oldest first


@dataclass
class World:
    """A roster snapshot for one case: every agent plus when each was last used."""

    agents: List[AgentSpec]
    last_used: Dict[str, datetime] = field(default_factory=dict)


# name -> (description, {category: [messages]}, follow-up opener)
# The opener is what the user asked earlier; it goes in the transcript of follow-up cases.
_T = {
    "Email to Alice Chen": ("Draft an email to Alice Chen proposing lunch on Friday near her office.", {
        "ambiguous": ["tell alice chen friday lunch works"], "followup": ["did she reply?", "actually make it 1pm instead"]},
        "ask alice chen if she's free for lunch friday"),
    "Alice Moreno Lease Renewal": ("Email the landlord Alice Moreno about renewing the apartment lease and the rent increase.", {
        "ambiguous": ["ask alice about the rent increase"], "paraphrase": ["has my landlord gotten back to me?"], "followup": ["push back on the price a bit"]},
        "email my landlord about renewing"),
    "Q3 Budget Analysis": ("Find the Q3 budget spreadsheet emails and summarize overspend by department.", {
        "direct": ["what did we find in the q3 budget?"], "paraphrase": ["which departments blew past their spending last quarter?"], "followup": ["send that summary to dana"]},
        "can you dig through the q3 budget emails"),
    "Tokyo Restaurant Search": ("Search email for Tokyo restaurant recommendations and reservations for the April trip.", {
        "direct": ["any more tokyo restaurant ideas?"], "paraphrase": ["where were we going to eat sushi in japan?"], "followup": ["book the second one"]},
        "find the tokyo restaurant recs people sent me"),
    "Dentist Appointment": ("Find the next dentist appointment with Dr. Patel and set a reminder the day before.", {
        "direct": ["when's my dentist appointment?"], "paraphrase": ["when am i getting my teeth cleaned?"], "dormant": ["reschedule the dr patel visit"]},
        "when do i see the dentist"),
    "Mom's Birthday Reminder": ("Set a yearly reminder for mom's birthday on March 3 and draft gift ideas.", {
        "direct": ["what did we decide for mom's birthday?"], "paraphrase": ["did we ever pick a present for my mother?"], "dormant": ["move the mom birthday reminder a week earlier"]},
        "remind me about mom's birthday"),
    "United Flight Refund": ("Email United Airlines customer support about a refund for the cancelled Denver flight.", {
        "direct": ["any update from united on the refund?"], "paraphrase": ["did the airline ever pay me back for that cancelled trip?"], "followup": ["tell them i want cash not a voucher"]},
        "email united about getting my money back"),
    "Vercel Job Offer": ("Track the Vercel job offer thread with recruiter Maya and draft a salary counter.", {
        "direct": ["reply to the vercel offer"], "paraphrase": ["ask the recruiter if there's room on base salary"], "followup": ["make it sound less desperate"]},
        "draft a counter for the vercel offer"),
    "Landscaping Invoice": ("Find the invoice from Green Thumb Landscaping and reply asking for an itemized bill.", {
        "direct": ["did green thumb send the itemized invoice?"], "paraphrase": ["did the yard guys explain what they charged me for?"], "dormant": ["pull up that landscaping invoice"]},
        "ask the landscapers for an itemized bill"),
    "Weekly Gym Reminder": ("Create a recurring reminder for the gym every Monday, Wednesday and Friday at 7am.", {
        "direct": ["skip my gym reminder this friday"], "paraphrase": ["stop waking me up for workouts"], "followup": ["make it 6:30 instead"]},
        "remind me to hit the gym mon wed fri at 7"),
    "Email to Professor Nguyen": ("Draft an email to Professor Nguyen requesting a recommendation letter for grad school.", {
        "direct": ["follow up with professor nguyen"], "paraphrase": ["is my rec letter done yet?"], "dormant": ["thank professor nguyen for the letter"]},
        "ask professor nguyen for a rec letter"),
    "Car Insurance Renewal": ("Compare the Geico car insurance renewal quote with Progressive and reply before the 20th.", {
        "direct": ["what was the geico renewal quote?"], "paraphrase": ["am i still covered to drive after the 20th?"], "followup": ["go with the cheaper one"]},
        "compare my car insurance quotes"),
    "Sarah Wedding RSVP": ("Reply to Sarah and Mike's wedding invitation with a yes plus one and note the dietary needs.", {
        "direct": ["did i rsvp to sarah's wedding?"], "paraphrase": ["let the couple know my date is vegetarian"], "ambiguous": ["tell sarah i'm bringing a plus one to the ceremony"]},
        "rsvp yes to sarah's wedding"),
    "Sarah Kim Design Review": ("Schedule the mobile app design review with Sarah Kim and share the mockup feedback.", {
        "ambiguous": ["send sarah the feedback on the mockups"], "paraphrase": ["when are we going over the new app screens?"], "followup": ["push it to thursday"]},
        "set up the design review with sarah kim"),
    "Apartment Wifi Outage": ("Email Comcast support about the repeated internet outages and request a bill credit.", {
        "direct": ["did comcast give me the credit?"], "paraphrase": ["my internet is down again, complain for me"], "followup": ["attach the ticket number too"]},
        "complain to comcast about the outages"),
    "Series A Investor Update": ("Draft the monthly investor update with revenue, burn rate and hiring numbers.", {
        "direct": ["start on this month's investor update"], "paraphrase": ["let our backers know how the company's doing"], "followup": ["add that we hired two engineers"]},
        "draft the investor update"),
    "Passport Renewal": ("Track the passport renewal application status and remind me of the expiry date.", {
        "direct": ["where's my passport renewal at?"], "paraphrase": ["can i still travel internationally in june with my documents?"], "dormant": ["check on the passport application"]},
        "track my passport renewal"),
    "Electric Bill Autopay": ("Find the PG&E electric bill and set a monthly reminder to check autopay went through.", {
        "direct": ["did the pg&e bill go through?"], "paraphrase": ["did i pay for power this month?"], "followup": ["remind me on the 5th instead"]},
        "keep an eye on my electric bill"),
    "Book Club Scheduling": ("Coordinate the next book club date with Priya, Tom and Lena over email.", {
        "direct": ["when's the next book club?"], "paraphrase": ["see when everyone can meet to discuss the novel"], "followup": ["tom can't do tuesday, try another day"]},
        "find a date for book club"),
    "Priya Contract Redlines": ("Send Priya in legal the vendor contract redlines and track her comments.", {
        "ambiguous": ["did priya finish marking up the contract?"], "paraphrase": ["is the lawyer done with the vendor paperwork?"], "followup": ["ask her to hurry, we sign monday"]},
        "send priya the vendor contract"),
    "Dog Vet Checkup": ("Book the annual vet checkup and vaccines for Biscuit the dog.", {
        "direct": ["when is biscuit's vet checkup?"], "paraphrase": ["is the puppy due for his shots?"], "dormant": ["book biscuit in again"]},
        "book biscuit's checkup"),
    "Airbnb Lisbon Booking": ("Message the Airbnb host in Lisbon about early check-in and parking.", {
        "direct": ["did the lisbon airbnb host reply?"], "paraphrase": ["can we drop our bags early at the place in portugal?"], "followup": ["also ask if there's a crib"]},
        "message the lisbon airbnb host"),
    "1099 Tax Documents": ("Collect 1099 tax forms from email and forward them to the accountant Robert.", {
        "direct": ["are all my 1099s in?"], "paraphrase": ["does my accountant have everything he needs?"], "dormant": ["forward the late 1099 to robert"]},
        "round up my 1099s"),
    "Marathon Training Plan": ("Set reminders for the Boston marathon training runs and long run on Sundays.", {
        "direct": ["what's my marathon long run this week?"], "paraphrase": ["how far am i supposed to jog this sunday?"], "followup": ["my knee hurts, pause it for a week"]},
        "set up reminders for marathon training"),
    "IKEA Delivery Complaint": ("Email IKEA about the damaged desk delivery and ask for a replacement.", {
        "direct": ["did ikea respond about the desk?"], "paraphrase": ["the furniture showed up broken, are they sending another?"], "followup": ["send them the photos"]},
        "complain to ikea about the broken desk"),
    "Kids Soccer Schedule": ("Find the youth soccer league schedule email and add reminders for Leo's games.", {
        "direct": ["what time is leo's soccer game?"], "paraphrase": ["when does my son play this weekend?"], "followup": ["remind me an hour before instead"]},
        "find leo's soccer schedule"),
    "AWS Cost Alert": ("Investigate the AWS billing alert emails and find what caused the spike.", {
        "direct": ["what caused the aws spike?"], "paraphrase": ["why is our cloud hosting so expensive all of a sudden?"], "followup": ["forward that to the infra team"]},
        "look into the aws billing alert"),
    "Email to Bob Tanaka": ("Email Bob Tanaka to reschedule the Thursday sales pipeline call.", {
        "ambiguous": ["tell bob tanaka thursday's off"], "followup": ["did he say yes?", "cc his assistant on that"]},
        "move my thursday call with bob tanaka"),
    "Bob Plumbing Estimate": ("Ask Bob's Plumbing for a written estimate to fix the kitchen sink leak.", {
        "ambiguous": ["ask bob how much to fix the sink"], "paraphrase": ["how much will it cost to stop the kitchen from dripping?"], "dormant": ["did bob ever send the plumbing estimate?"]},
        "get an estimate for the sink"),
    "Spanish Class Homework": ("Remind me every Tuesday to finish the Spanish class homework before the 6pm lesson.", {
        "direct": ["cancel this week's spanish homework reminder"], "paraphrase": ["did my language teacher send anything new?"], "dormant": ["restart the spanish class reminders"]},
        "remind me about spanish homework"),
}

_NEW = [
    "email the hoa about the broken gate", "remind me to water the ferns every sunday",
    "find the receipt for my espresso machine", "write to coach ramirez about the swim meet",
    "ask hannah if she can cat-sit in february", "look up my library card number",
    "draft a thank you note to the hospice nurses", "remind me to return the rental tux monday",
    "find the warranty for the dishwasher", "email zoning about the shed permit",
    "ask ingrid for her lasagna recipe", "set a reminder to renew my fishing license",
]

# Unrelated exchange placed after the opener so follow-ups are not always the very last topic.
_SMALL_TALK = [("user_message", "thanks"), ("poke_reply", "anytime.")]


def _split_for(index: int, total: int) -> str:
    """Seeded half/half split, fixed before any strategy was scored."""

    order = list(range(total))
    random.Random(SPLIT_SEED).shuffle(order)
    return "dev" if order.index(index) < total // 2 else "test"


def _exchange(name: str, opener: str, with_report: bool) -> List[Tuple[str, str]]:
    out = [("user_message", opener), ("poke_reply", "on it.")]
    if with_report:
        out.append(("agent_message", f"[SUCCESS] {name}: Done, details are ready."))
    out.append(("poke_reply", "all set, it's handled."))
    return out


def build_cases() -> List[Case]:
    """Cases split by agent, so no agent tuned on in dev is ever a target in test.

    Every conversation first covers two unrelated tasks, because real chats jump between topics.
    Follow-ups then add the exchange they refer to. Half of the exchanges include the agent's
    report (which names the agent, as in production); the rest only have the user's wording.
    """

    items = list(_T.items())
    cases: List[Case] = []

    def noise(case_id: str, skip: Optional[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
        rng = random.Random(f"noise:{case_id}")
        others = rng.sample([item for item in items if item[0] != skip], 2)
        lines = [line for name, spec in others for line in _exchange(name, spec[2], rng.random() < 0.5)]
        return lines, [name for name, _ in others]

    for index, (name, (_, by_category, opener)) in enumerate(items):
        for category, messages in by_category.items():
            for number, message in enumerate(messages):
                case_id = f"{category}-{index:02d}-{number}"
                lines, recent = noise(case_id, name)
                if category == "followup":
                    lines += _exchange(name, opener, (index // 2 + number) % 2 == 0) + _SMALL_TALK
                    recent.append(name)
                cases.append(Case(case_id, category, _split_for(index, len(items)), message, name, tuple(lines), tuple(recent)))
    for index, message in enumerate(_NEW):
        case_id = f"new-{index:02d}"
        lines, recent = noise(case_id, None)
        cases.append(Case(case_id, "new", _split_for(index, len(_NEW)), message, None, tuple(lines), tuple(recent)))
    return cases


_PEOPLE = ["Omar Haddad", "Lena Fischer", "Raj Mehta", "Sofia Rossi", "Tom Becker", "Grace Liu", "Ivan Petrov", "Nina Costa",
           "Marcus Reed", "Yuki Sato", "Elena Vargas", "Hugo Martin", "Fatima Noor", "Owen Clarke", "Dana Price",
           "Alice Wong", "Alice Romero", "Bob Larsen", "Bob Okafor", "Sarah Patel", "Sarah Lindqvist", "Priya Shah", "Mike Donnelly"]
_COMPANIES = ["Stripe", "Figma", "Notion", "Datadog", "Shopify", "Delta", "Hertz", "Verizon", "Target", "Costco", "Adobe", "Zoom"]
_CITIES = ["Paris", "Austin", "Chicago", "Seoul", "Berlin", "Toronto", "Miami", "Oslo"]
_PERSON_T = [("Email to {p}", "Email {p} to check in about the project handoff."),
             ("{p} Coffee Chat", "Find a time for coffee with {p} next week."),
             ("{p} Intro Call", "Schedule an intro call with {p} and send the calendar link."),
             ("{p} Expense Report", "Forward the expense report to {p} for approval."),
             ("{p} Birthday Gift", "Remind me to order a birthday gift for {p}."),
             ("{p} Meeting Notes", "Find the meeting notes {p} sent and summarize them."),
             ("{p} Reference Check", "Email {p} for a reference on a candidate."),
             ("{p} Slide Deck", "Send {p} comments on the onboarding slide deck."),
             ("{p} Dinner Plans", "Plan dinner with {p} on Saturday night."),
             ("{p} Package Pickup", "Remind me to pick up the package left with {p}.")]
_COMPANY_T = [("{c} Subscription", "Find the {c} subscription receipt and cancel it."),
              ("{c} Support Ticket", "Email {c} support about the login problem."),
              ("{c} Invoice", "Find the latest {c} invoice and forward it to accounting."),
              ("{c} Partnership", "Reply to the {c} partnership proposal."),
              ("{c} Newsletter Digest", "Summarize the {c} newsletter every Monday."),
              ("{c} Security Alert", "Check whether the {c} security alert email is real.")]
_CITY_T = [("{c} Hotel Search", "Search email for hotel options in {c}."),
           ("{c} Flight Options", "Find flight confirmations for the {c} trip."),
           ("{c} Conference", "Register for the conference in {c} and track the schedule."),
           ("{c} Restaurant Search", "Search email for restaurant recommendations in {c}."),
           ("{c} Office Visit", "Coordinate the {c} office visit with facilities."),
           ("{c} Weather Reminder", "Remind me to check the weather before flying to {c}.")]
_NUMBERED = [("Project {n} Status", "Ask the team for a status update on project {n}."),
             ("Order {n} Tracking", "Track the shipping status of order {n}."),
             ("Candidate {n} Screening", "Review the resume for candidate {n} and reply to the recruiter.")]


def filler_agents() -> List[AgentSpec]:
    out = [AgentSpec(a.format(p=p), b.format(p=p)) for p in _PEOPLE for a, b in _PERSON_T]
    out += [AgentSpec(a.format(c=c), b.format(c=c)) for c in _COMPANIES for a, b in _COMPANY_T]
    out += [AgentSpec(a.format(c=c), b.format(c=c)) for c in _CITIES for a, b in _CITY_T]
    out += [AgentSpec(a.format(n=n), b.format(n=n)) for n in range(101, 401) for a, b in _NUMBERED]
    return out


def core_agents() -> List[AgentSpec]:
    return [AgentSpec(name, spec[0]) for name, spec in _T.items()]


def build_world(case: Case, size: int = 500, seed: int = SEED) -> World:
    """Roster of `size` agents with realistic usage times; only the target's recency depends on the case."""

    rng = random.Random(seed)
    core, filler = core_agents(), filler_agents()
    base, numbered = filler[:350], filler[350:]
    picked = (base + rng.sample(numbered, max(0, size - len(core) - len(base))))
    rng.shuffle(picked)
    agents = core + picked[: max(0, size - len(core))]
    rng.shuffle(agents)

    # Usage is skewed: a few agents today, a long tail over three months.
    last_used = {a.name: NOW - timedelta(days=min(90.0, rng.expovariate(1 / 20.0))) for a in agents}

    case_rng = random.Random(f"{seed}:{case.id}")
    for position, name in enumerate(reversed(case.recent_agents)):
        last_used[name] = NOW - timedelta(minutes=3 + 10 * position + case_rng.uniform(0, 5))
    if case.expected:
        if case.category == "followup":
            # Other work happened in parallel and finished more recently.
            others = [a.name for a in agents if a.name != case.expected]
            for name in case_rng.sample(others, 4):
                last_used[name] = NOW - timedelta(minutes=case_rng.uniform(0, 2))
        elif case.category == "dormant":
            last_used[case.expected] = NOW - timedelta(days=case_rng.uniform(31, 90))
        else:
            last_used[case.expected] = NOW - timedelta(days=case_rng.uniform(0.5, 25))
    return World(agents, last_used)


def render_transcript(case: Case) -> str:
    """Same tag format OpenPoke writes to its conversation log."""

    return "\n".join(f'<{tag} timestamp="2026-12-13 17:50:00">{text}</{tag}>' for tag, text in case.transcript)
