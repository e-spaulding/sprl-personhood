import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
import numpy as np
significant_p_value = 0.01

data_from = 'coha'
use_pre_registered = False
N = 5

entities = pd.read_csv(f'data/grouped_and_labeled_data/{data_from}_mean_entity_scores.csv')

if use_pre_registered:
    pre_registered_entities = ['human','man', 'woman', 'boy',
                           'girl', 'father', 'mother', 'dad',
                            'mom', 'grandfather', 'grandmother', 'baby',
                            'infant', 'fetus', 'corpse', 'dog',
                            'puppy', 'cat', 'kitten', 'frog',
                            'ant', 'fish', 'mouse', 'bird',
                            'shark', 'elephant', 'beetle', 'insect',
                            'chimpanzee', 'monkey', 'primate']
    entities = entities[entities['entity'].isin(pre_registered_entities)].copy()

top_entities = entities[entities['n'] >= N].copy()

pairs_to_subtract = [
    ('dowty_proto_agent', 'dowty_experiencer'), ('sentient', 'volition'), ('instigation', 'volition'),
    ('sentient', 'awareness')
]

for prop1, prop2 in pairs_to_subtract:
    scores1 = top_entities[top_entities['property'] == prop1]
    scores2 = top_entities[top_entities['property'] == prop2]
    # get the row
    diff_scores = scores1[['entity', 'mean_score']].set_index('entity').subtract(
        scores2.set_index('entity')[['mean_score']], fill_value=0).reset_index()
    diff_scores['property'] = f'{prop1}-{prop2}'
    diff_scores.rename(columns={'mean_score': 'mean_score'}, inplace=True)
    # append to top_entities
    top_entities = pd.concat([top_entities, diff_scores], ignore_index=True)

# save to csv (if desired)
# top_entities.to_csv('data/grouped_and_labeled_data/coha_top_entities_with_diff.csv', index=False)

# make dowty_instrument_binary property
instrument_binary_scores = top_entities[top_entities['property'] == 'dowty_instrument'][['entity', 'binary_mean_score']].copy()
instrument_binary_scores['property'] = 'dowty_instrument_binary'
instrument_binary_scores.rename(columns={'binary_mean_score': 'mean_score'}, inplace=True)
top_entities = pd.concat([top_entities, instrument_binary_scores], ignore_index=True)

labels = top_entities['property'].unique()

# pivot so that each property has its own column
top_entities = top_entities.pivot(index='entity', columns='property', values='mean_score').reset_index()
# add col for n
top_entities = top_entities.merge(entities[['entity', 'n']].drop_duplicates(), on='entity')

print(top_entities.head())

if data_from == 'coha' or data_from == 'gold':
    # Survey results from Ash et. al. for verification of the SPRL Measures
    items_agg = pd.read_csv('/Users/elizabeth/Code/sprl-applications/data/agency-patiency-survey/items-agg.csv')
    # only take entities from top_entities
    items_agg = items_agg[items_agg['item'].isin(top_entities['entity'])]
    # sort the same as top_entities (first add n for sorting)
    items_agg = items_agg.merge(top_entities[['entity', 'n']], left_on='item', right_on='entity')
    items_agg = items_agg.sort_values(by='n', ascending=False)
    items_agg = items_agg.drop(columns='n')

    #keys of interest
    keys_of_interest_coha = ['agency', 'patiency', 'diff']
    items_agg_with_only_keys_of_interest = items_agg[['item'] + keys_of_interest_coha]
    combined_results = items_agg_with_only_keys_of_interest.merge(top_entities, left_on='item', right_on='entity') # merge all for visualization
    # convert to ranks
    for k in keys_of_interest_coha:
        combined_results[f'{k}-rank'] = combined_results[k].rank()

elif data_from == 'acl':
    avg_results = pd.read_csv('anthro_entity_avg_results_V5.csv')
    # now sort according to entities df
    avg_results = avg_results[avg_results['original_term'].isin(top_entities['entity'])].copy()

    # print out missing entities
    missing_entities = set(top_entities['entity']) - set(avg_results['original_term'])
    print(f'Missing entities: {missing_entities}')

    # drop missing entities from entities df
    top_entities = top_entities[top_entities['entity'].isin(avg_results['original_term'])].copy()

    top_entities.sort_values(by='entity', inplace=True)
    avg_results.sort_values(by='original_term', inplace=True)

    # merge any_proto_agent_property with avg_results
    combined_results = avg_results.merge(top_entities, left_on='original_term', right_on='entity')

# save to csv (if desired)
combined_results.to_csv(f'data/grouped_and_labeled_data/{data_from}_combined_results.csv', index=False)

corr_stats = []

size_e = len(combined_results)
print(f'|E| = {size_e}')

if data_from == 'coha' or data_from == 'gold':
    keys_to_score_against = ['agency', 'patiency', 'diff']
elif data_from == 'acl':
    keys_to_score_against = ['anthroscore']
for key in keys_to_score_against:
    for l in labels:
        x = combined_results[key]
        y = combined_results[l]
        
        # Check if either array is constant
        if x.nunique() == 1 or y.nunique() == 1:
            pearson_r, pearson_p = np.nan, np.nan
            spearman_r, spearman_p = np.nan, np.nan
        else:
            pearson_r, pearson_p = pearsonr(x, y)
            spearman_r, spearman_p = spearmanr(x, y)

        something_was_printed = False
        if pearson_p < significant_p_value:
            print(f'"{l}" correlation w/ "{key}": Pearson\'s r={pearson_r} (significant, p={pearson_p})')
            something_was_printed = True
            
        if spearman_p < significant_p_value:
            print(f'"{l}" correlation w/ "{key}": Spearman\'s r={spearman_r} (significant, p={spearman_p})')
            something_was_printed = True

        if something_was_printed:
            print()
    
        corr_stats.append({'|E|': size_e, 'metric1': key, 'metric2': l, 'pearson_r': pearson_r, 'pearson_p': pearson_p, 'spearman_r': spearman_r, 'spearman_p': spearman_p})
        
    if key == 'diff':
        # also get correlation with lax_proto_agent-lax_experiencer
        pearson_r, pearson_p = pearsonr(items_agg[key], top_entities['dowty_proto_agent-dowty_experiencer'])
        spearman_r, spearman_p = spearmanr(items_agg[key], top_entities['dowty_proto_agent-dowty_experiencer'])
        something_was_printed = False
        if pearson_p < significant_p_value:
            print(f'"dowty_proto_agent-dowty_experiencer" correlation w/ "{key}": Pearson\'s r={pearson_r} (significant, p={pearson_p})')
            something_was_printed = True
        if spearman_p < significant_p_value:
            print(f'"dowty_proto_agent-dowty_experiencer" correlation w/ "{key}": Spearman\'s r={spearman_r} (significant, p={spearman_p})')
            something_was_printed = True

        if something_was_printed:
            print()

        corr_stats.append({'|E|': size_e, 'metric1': key, 'metric2': 'dowty_proto_agent-dowty_experiencer', 'pearson_r': pearson_r, 'pearson_p': pearson_p, 'spearman_r': spearman_r, 'spearman_p': spearman_p})
    print()

corr_df = pd.DataFrame(corr_stats)

shortened_names = {
    'dowty_proto_agent': 'agent',
    'dowty_experiencer': 'experiencer',
    'dowty_proto_agent-dowty_experiencer': 'agent - experiencer',
    'dowty_instrument': 'instrument',
    'dowty_instrument_binary': 'instrument (binary score)',
    'independent_existence': 'independent existence',
    'agency': r'agency ($a_H$)',
    'patiency': r'patiency ($p_H$)',
    'diff': r'$a_H - p_H$'
}

if data_from == 'acl':
    pairs_to_keep = [
        ('anthroscore', 'dowty_proto_agent'), ('anthroscore', 'instigation'), ('anthroscore', 'volition'), ('anthroscore', 'sentient'), ('anthroscore', 'awareness'),
        ('anthroscore', 'dowty_experiencer'), ('anthroscore', 'independent_existence'), ('anthroscore', 'change_of_location'), ('anthroscore', 'dowty_instrument_binary'),
        ('anthroscore', 'dowty_instrument')
    ]
elif data_from == 'coha' or data_from == 'gold':
    pairs_to_keep = [
        ('agency', 'dowty_proto_agent'), ('agency', 'instigation'), ('agency', 'volition'), ('agency', 'sentient'), ('agency', 'awareness'),
        ('agency', 'independent_existence'), ('agency', 'change_of_location'),
        ('patiency', 'dowty_experiencer'), ('patiency', 'sentient'), ('patiency', 'awareness'),
        ('diff', 'dowty_proto_agent-dowty_experiencer'), ('diff', 'dowty_experiencer'),
        ('patiency', 'dowty_proto_agent')
    ]

rows = []

for m1, m2 in corr_df[['metric1', 'metric2']].values:
    if (m1, m2) in pairs_to_keep:
        row = corr_df[(corr_df['metric1'] == m1) & (corr_df['metric2'] == m2)]
        rows.append(row)

corr_df = pd.concat(rows, ignore_index=True)

renamed_metrics = {}
for m2 in corr_df['metric2'].unique():
    if m2 in shortened_names.keys():
        renamed_metrics[m2] = shortened_names[m2]
    else:
        renamed_metrics[m2] = m2.replace('_', ' ')

if data_from == 'coha':
    corr_df = corr_df[(corr_df['metric1'] == 'agency') | (corr_df['metric1'] == 'patiency') | (corr_df['metric1'] == 'diff')]
elif data_from == 'acl':
    corr_df = corr_df[corr_df['metric1'] == 'anthroscore']

corr_df['metric2'] = corr_df['metric2'].map(renamed_metrics)
corr_df['metric1'] = corr_df['metric1'].map(shortened_names)


# round the values to 3 decimal places and truncate the zeroes
corr_df = corr_df.map(lambda x: f'{x:.3f}' if type(x) == float else x)
# rename the columns
cols_to_rename = {'|E|': '$|E|$', 'metric1': '$H$ Measure', 'metric2': 'SPRL Measure', 'pearson_r': r"Pearson's $\rho$", 'pearson_p': '$p$ (Pearson)', 'spearman_r': r"Spearman's $\rho$", 'spearman_p': '$p$ (Spearman)'}
corr_df.rename(columns=cols_to_rename, inplace=True)
corr_df = corr_df.drop(columns=['$|E|$'])
if data_from == 'acl':
    # drop metric1
    corr_df = corr_df.drop(columns=['$H$ Measure', '$p$ (Pearson)', '$p$ (Spearman)'])
corr_df.to_latex(f'tex/all_{data_from}_correlations.tex', index=False)