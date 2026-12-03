"""Data preparation for the academic-bullying PLOS One revision.

Single authoritative preprocessing path. Reads the deposited survey export
(Results.xlsx, Sheet1) and produces the analytic frame used by every table and
figure in the revised manuscript and SI.
"""
import numpy as np
import pandas as pd

TEPPER = [
    'Ridicules me',
    'Reminds me of my past failures or mistakes',
    'Tells me my thoughts or feelings are stupid',
    "Tells me I'm incompetent",
    'Expresses anger at me when he/she is mad for another reason',
    'Makes negative comments about me to others',
    'Puts me down in front of others',
    'Blames me to save him/herself embarrassment',
    'Gives me the silent treatment',
    'Does not allow me to interact with my coworkers',
    "Doesn't give me credit for my work",
    'Invades my privacy',
    "Doesn't give me credit for jobs requiring a lot of effort",
    'Breaks promises he/she makes',
    'Lies to me',
]

CTX = [
    'Gave me a bad/unfair recommendation',
    'Cancelled or threatened to cancel my visa',
    'Unnecessarily lengthened my stay in his/her lab',
    'Took away my funding or threatened to take away my funding',
    'Encouraged others to mistreat me',
    'Used my data in papers/patents without acknowledging my contribution',
    'Violated authorship contribution guidelines',
    'Forced me to sign away my rights',
    'Violated my intellectual property rights',
    'Cancelled or threatened to cancel my current appointment/position',
]

# Short labels for tables/figures
SHORT = {
    'Ridicules me': 'Ridicule',
    'Reminds me of my past failures or mistakes': 'Reminders of past failures',
    'Tells me my thoughts or feelings are stupid': 'Thoughts/feelings called stupid',
    "Tells me I'm incompetent": 'Told incompetent',
    'Expresses anger at me when he/she is mad for another reason': 'Displaced anger',
    'Makes negative comments about me to others': 'Negative comments to others',
    'Puts me down in front of others': 'Public put-down',
    'Blames me to save him/herself embarrassment': 'Blame-shifting',
    'Gives me the silent treatment': 'Silent treatment',
    'Does not allow me to interact with my coworkers': 'Isolation from coworkers',
    "Doesn't give me credit for my work": 'Credit withheld (work)',
    'Invades my privacy': 'Privacy invasion',
    "Doesn't give me credit for jobs requiring a lot of effort": 'Credit withheld (effort)',
    'Breaks promises he/she makes': 'Broken promises',
    'Lies to me': 'Deception',
    'Gave me a bad/unfair recommendation': 'Unfair recommendation',
    'Cancelled or threatened to cancel my visa': 'Visa threat',
    'Unnecessarily lengthened my stay in his/her lab': 'Prolonged lab stay',
    'Took away my funding or threatened to take away my funding': 'Funding threat',
    'Encouraged others to mistreat me': 'Encouraged mistreatment',
    'Used my data in papers/patents without acknowledging my contribution': 'Unacknowledged data use',
    'Violated authorship contribution guidelines': 'Authorship violation',
    'Forced me to sign away my rights': 'Forced rights waiver',
    'Violated my intellectual property rights': 'IP violation',
    'Cancelled or threatened to cancel my current appointment/position': 'Position threat',
}

# Tepper response labels -> ordinal level (Tepper 2000 anchors)
TEPPER_LEVELS = {
    "Can't remember": 1,       # "I cannot remember him/her ever using this behavior with me"
    'Seldom': 2,               # "He/she very seldom uses this behavior with me"
    'Occasionally': 3,         # "He/she occasionally uses this behavior with me"
    'Moderately': 4,           # "He/she uses this behavior moderately often with me"
    'Very often': 5,           # "He/she uses this behavior very often with me"
}
TEPPER_LEVEL_LABELS = {1: 'Cannot remember', 2: 'Very seldom', 3: 'Occasionally',
                       4: 'Moderately often', 5: 'Very often'}

# A priori endorsement threshold for the ordinal items: "occasionally" or more often.
ENDORSE_MIN = 3

ROLES = ['Principal Investigator', 'Department Chair', 'Group Leader', 'Lab Supervisor']
AGES = ['25-35', '36-45', '46-55', '56-65', 'Over 66']

# Country arrives as unlabelled numeric Qualtrics codes; only the two largest
# strata are large enough to analyse. See SI data-provenance note.
COUNTRY_CODES = {187.0: 'United States', 185.0: 'United Kingdom'}


def load_raw(path):
    raw = pd.read_excel(path, sheet_name='Sheet1')
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.loc[:, [c for c in raw.columns if not c.startswith('Unnamed')]]
    raw.insert(0, 'resp_id', np.arange(1, len(raw) + 1))
    return raw


def harmonise(raw):
    df = raw.copy()

    for c in TEPPER:
        s = df[c].astype('object').map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
        df[c] = s.map(TEPPER_LEVELS).astype('Float64')

    for c in CTX:
        s = df[c].astype('object').map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
        df[c] = s.map({'Yes': 1.0, 'No': 0.0}).astype('Float64')

    df['role'] = df['Perpetrator academic position'].where(
        df['Perpetrator academic position'].isin(ROLES))

    # Ethnicity: 'White0' is a data-entry variant of 'White'; strata < 40 pooled.
    eth = df['Ethnicity'].replace({'White0': 'White'})
    keep_eth = ['White', 'Asian', 'Middle Eastern', 'East Indian', 'Hispanic']
    df['ethnicity'] = eth.where(eth.isin(keep_eth), other='Other/multiple')
    df.loc[eth.isna(), 'ethnicity'] = np.nan

    gen = df['Gender']
    df['gender'] = gen.where(gen.isin(['Male', 'Female']), other='Other/undisclosed')
    df.loc[gen.isna(), 'gender'] = np.nan

    df['age'] = df['Age'].where(df['Age'].isin(AGES))
    df['country'] = df['Country'].map(COUNTRY_CODES)
    df.loc[df['Country'].notna() & df['country'].isna(), 'country'] = 'Other/unspecified'

    df['n_tepper'] = df[TEPPER].notna().sum(axis=1)
    df['n_ctx'] = df[CTX].notna().sum(axis=1)
    return df


def analytic(df):
    """Analytic observation set: a named perpetrator role plus >=1 behaviour item."""
    keep = df['role'].notna() & ((df['n_tepper'] + df['n_ctx']) > 0)
    return df.loc[keep].reset_index(drop=True)


def endorsed(df):
    """Binary endorsement frame: Tepper >= 3, contextual == Yes. NaN preserved."""
    out = pd.DataFrame(index=df.index)
    for c in TEPPER:
        out[c] = (df[c] >= ENDORSE_MIN).astype('Float64').where(df[c].notna())
    for c in CTX:
        out[c] = df[c]
    return out


def flow(raw, df, an):
    """STROBE-style observation flow counts."""
    nt, nc = df['n_tepper'], df['n_ctx']
    rows = [
        ('Survey records in the deposited export', len(raw)),
        ('Reported experiencing or witnessing academic bullying', int((raw['Experienced academic bullying?'] == 1).sum())),
        ('Supplied a perpetrator academic position', int(df['Perpetrator academic position'].notna().sum())),
        ('Perpetrator position within the four analysed supervisory roles', int(df['role'].notna().sum())),
        ('Completed at least one of the 25 behaviour items (all records, whether or not a position was recorded)', int(((nt + nc) > 0).sum())),
        ('ANALYTIC SET: supervisory role and >=1 behaviour item', len(an)),
        ('  of which complete on all 15 Tepper items', int((an['n_tepper'] == 15).sum())),
        ('  of which complete on all 10 contextual items', int((an['n_ctx'] == 10).sum())),
        ('  of which complete on all 25 items', int(((an['n_tepper'] == 15) & (an['n_ctx'] == 10)).sum())),
        ('Excluded: no perpetrator position recorded', int(df['Perpetrator academic position'].isna().sum())),
        ('Excluded: position outside the four analysed roles', int((df['Perpetrator academic position'].notna() & df['role'].isna()).sum())),
        ('Excluded: blank on all 25 behaviour items', int(((nt + nc) == 0).sum())),
    ]
    return pd.DataFrame(rows, columns=['Stage', 'n'])
