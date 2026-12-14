# Indian dataset: screenshot and labelling guide

This is the team's hand-collected dataset (objective O1). Target: **400 public Indian Instagram accounts**, about **135 per member**, roughly half real and half fake.

There is no manual typing. Screenshot public profiles, sort them into folders, and the numbers are read off the screenshots.

## Rules

- Only **public** profiles. Look at them like a normal user in the Instagram app.
- **No scraping, no bots, no Instagram API.**
- Usernames are used only to count their length and digits. They are never written into the dataset.
- Each account is labelled by **two members, separately**. Don't look at each other's sorting first.
- **Delete the screenshots** once their numbers are in the sheet.

## Step 1: take screenshots (about 3 seconds each)

1. Open a public Indian profile.
2. Take one screenshot of the **top section**. It must show the username, profile photo, posts, followers, following and the full bio.
3. Name or number your screenshots so you can tell them apart. Phone default names like `Screenshot_2026...` are fine.

Where to look:

- **Likely fake:** comments under giveaway posts, "DM for promotion" spam, followers of accounts that grew suddenly.
- **Likely real:** public accounts of friends who agree to be included, real local businesses, creators with normal engagement.

## Step 2: sort into folders (this is your label)

Make three folders: `fake`, `real`, `unsure`. Move each screenshot into one.

| Fake signs | Real signs |
|---|---|
| No profile photo, or a stock or copied one | Personal photos posted over a long time |
| 0 to 3 posts | Regular posts with comments from real people |
| Follows 1,000+ accounts, very few followers | Followers and following roughly balanced |
| Username with long random digits (`priya83920174`) | Username based on a real name or business |
| Empty or spam bio ("earn daily", suspicious links) | Bio with real information |

If you're not sure, use `unsure`. Those accounts are left out automatically.

## Step 3: second label

Give your screenshots, **unsorted**, to the next member, who sorts them into their own `fake`, `real` and `unsure` folders:

- Nishtha's screenshots: second sort by Member 2
- Member 2's screenshots: second sort by Member 3
- Member 3's screenshots: second sort by Nishtha

## Step 4: get the numbers into the sheet

Zip both members' folders (e.g. `nishtha_sort.zip` and `member2_sort.zip`) and send them to Claude. Claude reads each screenshot and fills `FakeFinder_Indian_Dataset.xlsx`:

- the numbers
- both labels, taken from which folder each person put the screenshot in
- `screenshot_file`, so any row can be checked

Then delete the screenshots.

You can also fill the sheet yourselves: open the screenshot and type the numbers into the yellow cells.

## Columns

| Column | Meaning |
|---|---|
| `account_id` | IN_0001 ... IN_0405 (already filled) |
| `posts`, `followers`, `following` | The three numbers on the profile. 12.4K = 12400 |
| `has_profile_pic` | 1 = has a photo, 0 = default grey icon |
| `is_private` | 1 = private, 0 = public |
| `has_external_link` | 1 = a link in the bio, 0 = none |
| `bio_length` | Characters in the bio, emojis included (0 if empty) |
| `bio_indian_script` | 1 = bio has Hindi, Tamil, Telugu, Bengali or another Indian script |
| `username_length`, `username_digits` | Characters in the username, and how many are digits |
| `label_member_a`, `label_member_b` | `real`, `fake` or `unsure` |
| `screenshot_file` | File name of the screenshot (deleted afterwards) |

When finished, export the Accounts tab as CSV, name it `indian_accounts.csv`, and put it in this folder. Running `python scripts/run_experiments.py` prints the two-labeller agreement (Cohen's kappa). The target is 0.7 or higher.
