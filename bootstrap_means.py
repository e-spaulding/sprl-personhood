'''
Code used to create the entity_scores.csv files for the Reddit data.
Since the Reddit data is private, this code does not need to be run, but it is provided for transparency and reproducibility
'''

import pandas as pd
import numpy as np
import multiprocessing
import json

MAX_N_JOBS = 1 # change to higher number to parallelize

# Preliminaries and constants
entities_file = open('/data/reddit_entities.txt', 'r')
entities = entities_file.readlines()
entities = [e.strip() for e in entities]
entities_file.close()
aliases = {'llms': 'll ##ms',
    'llm': 'll ##m',
    'lms': 'l ##ms',
    'lm': 'l ##m',
    'ai': ['ai ##s'],
    'agi': 'ag ##i',
    'gpt': ['gp ##t - 4', 'gp ##t ##4', 'gp ##t - 4 ##o', 'gp ##t - 3', 'gp ##t - 3 . 5', '4 ##o',
            'gp ##t ##2', 'gp ##t ##3 . 5', 'gp ##t - 2', 'gp ##t', 'ins ##truct ##gp ##t', 'o ##3', 'gp ##t - 5', 'gp ##t ##5'],
    'chatgpt': ['chat ##gp ##t', 'chat ##gp ##t - 5'],
    'chat-gpt': 'chat - gpt',
    'grok': 'gr ##ok',
    'copilot': 'cop ##ilo ##t',
    'chatbot': 'chat ##bot',
    'chatbots': 'chat ##bots',
    'perplexity': 'per ##plex ##ity',
    'replika': 'rep ##lika',
    'deepseek': ['r ##1', 'deep ##see ##k'],
    'llama': ['ll ##ama', 'll ##ama ##2', 'll ##ama - 2', 'll ##ama - 3', 'll ##ama ##3', 'll ##ama - 7 ##b'],
    'olmo': 'ol ##mo',
    'gemma': ['gemma', 'gemma ##2'],
    'mistral': ['mist ##ral', 'mist ##ral - 7 ##b'],
    'claude': ['claude', 'claude ##2', 'son ##net']
    }
reverse_aliases = {}
for alias, real_name in aliases.items():
    if type(real_name) == str:
        reverse_aliases[real_name] = alias
    else:
        for r in real_name:
            reverse_aliases[r] = alias
all_possible_meaningful_arg_strs = []
for alias, real_name in aliases.items():
    if type(real_name) == str:
        all_possible_meaningful_arg_strs.append(real_name)
    else:
        all_possible_meaningful_arg_strs.extend(real_name)
all_possible_meaningful_arg_strs.extend(entities)

# Clusters and inferences
independent_existence_config = {'existed_before': True, 'existed_during': True, 'existed_after': True} 
dowty_instrument_config = {'instigation': True, 'volition': False, 'awareness': False, 'sentient': False, 'change_of_location': True}
all_proto_agent_entailments_config = {'instigation': True, 'volition': True, 'awareness': True, 'sentient': True, 'change_of_location': True, 'independent_existence': True} # dowty p. 578
dowty_experiencer_config = {'awareness': True, 'sentient': True, 'volition': False, 'instigation': False} # dowty p. 578

# all subreddits
ai_companion_subreddits = open('/data/subreddit_lists/ai_companion_communities.txt', 'r').readlines()
ai_companion_subreddits = [sub.strip() for sub in ai_companion_subreddits]
general_ai_subreddits = open('/data/subreddit_lists/general_ai_communities.txt', 'r').readlines()
general_ai_subreddits = [sub.strip() for sub in general_ai_subreddits]
top_20_subreddits = open('/data/subreddit_lists/top_20_reddit_communities.txt', 'r').readlines()
top_20_subreddits = [subreddit.strip() for subreddit in top_20_subreddits]

#################################################################################################################################################################

def get_relevant_results_and_convert_to_df(results, data_from, all_possible_meaningful_arg_strs, reverse_aliases):
    '''
    Take SPRL JSON output and (1) filter to only include entities of interest, (2) calculate the cluster scores, and (3) convert to a DataFrame.

    results: dict, SPRL JSON output
    data_from: str, category name (or source of data)
    all_possible_meaningful_arg_strs: list of str, all argument strings to keep
    reverse_aliases: dict, mapping from argument string to canonical entity name
    Returns: pd.DataFrame with columns: subreddit, entity, sentence_id, predicate_id, argument_id, property, logit_score, normalized_logit_score, binary_score, normalized_binary_score
    '''
    rows = []
    for stc_id in results.keys():
        # Iterate thru preds and args
        if 'predicates' in results[stc_id].keys():
            for predicate_dict in results[stc_id]['predicates']:
                if 'arguments' in predicate_dict.keys():
                    for arg_dict in predicate_dict['arguments']:
                        if arg_dict['text'].lower() in all_possible_meaningful_arg_strs:
                            arg_alias = reverse_aliases.get(arg_dict['text'].lower(), arg_dict['text'].lower())
                            arg_dict['alias'] = arg_alias
                            property_logits = {property_dict['property']: property_dict['raw_prediction'] for property_dict in arg_dict['properties']}
                            for p_ in property_logits.keys():
                                row = {
                                    'subreddit': data_from,
                                    'entity': arg_dict['alias'],
                                    'sentence_id': stc_id,
                                    'predicate_id': predicate_dict['position'],
                                    'argument_id': arg_dict['position'],
                                    'property': p_,
                                    'logit_score': property_logits[p_],
                                    'normalized_logit_score': property_logits[p_],
                                    'binary_score': 1 if property_logits[p_] > 0.5 else 0,
                                    'normalized_binary_score': 1 if property_logits[p_] > 0.5 else 0
                                }
                                rows.append(row)
                            # now, add the clusters: independent_existence, dowty_proto_agent, dowty_experiencer
                            independent_existence = 0
                            binary_independent_existence = 0
                            for prop, val in independent_existence_config.items():
                                if val and property_logits[prop] > 0.5:
                                    independent_existence += property_logits[prop]
                                    binary_independent_existence += 1
                                elif not val and property_logits[prop] <= 0.5:
                                    binary_independent_existence += 1
                            property_logits['independent_existence'] = independent_existence / len(independent_existence_config)
                            row = {
                                'subreddit': data_from,
                                'entity': arg_dict['alias'],
                                'sentence_id': stc_id,
                                'predicate_id': predicate_dict['position'],
                                'argument_id': arg_dict['position'],
                                'property': 'independent_existence',
                                'logit_score': independent_existence,
                                'normalized_logit_score': independent_existence / len(independent_existence_config),
                                'binary_score': binary_independent_existence,
                                'normalized_binary_score': binary_independent_existence / len(independent_existence_config)
                            }
                            rows.append(row)
                            dowty_proto_agent = 0
                            binary_proto_agent = 0
                            for prop, val in all_proto_agent_entailments_config.items():
                                if val and property_logits[prop] > 0.5:
                                    dowty_proto_agent += property_logits[prop]
                                    binary_proto_agent += 1
                                elif not val and property_logits[prop] <= 0.5:
                                    binary_proto_agent += 1
                            row = {
                                'subreddit': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
                                'property': 'dowty_proto_agent', 'logit_score': dowty_proto_agent, 'normalized_logit_score': dowty_proto_agent / (len(all_proto_agent_entailments_config) + 2),
                                'binary_score': binary_proto_agent,
                                'normalized_binary_score': binary_proto_agent / len(all_proto_agent_entailments_config) # since we only have 0/1 for independent existence
                            }
                            rows.append(row)
                            dowty_experiencer = 0
                            binary_dowty_experiencer = 0
                            for prop, val in dowty_experiencer_config.items():
                                if val and property_logits[prop] > 0.5:
                                    dowty_experiencer += property_logits[prop]
                                    binary_dowty_experiencer += 1
                                elif not val and property_logits[prop] <= 0.5:
                                    binary_dowty_experiencer += 1
                            row = {
                                'subreddit': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
                                'property': 'dowty_experiencer', 'logit_score': dowty_experiencer, 'normalized_logit_score': dowty_experiencer / len([k for k,v in dowty_experiencer_config.items() if v]),
                                'binary_score': binary_dowty_experiencer,
                                'normalized_binary_score': binary_dowty_experiencer / len(dowty_experiencer_config)
                            }
                            rows.append(row)
                            dowty_instrument = 0
                            binary_dowty_instrument = 0
                            for prop, val in dowty_instrument_config.items():
                                if val and property_logits[prop] > 0.5:
                                    dowty_instrument += property_logits[prop]
                                    binary_dowty_instrument += 1
                                elif not val and property_logits[prop] <= 0.5:
                                    binary_dowty_instrument += 1
                            row = {
                                'subreddit': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
                                'property': 'dowty_instrument', 'logit_score': dowty_instrument, 'normalized_logit_score': dowty_instrument / len([k for k,v in dowty_instrument_config.items() if v]),
                                'binary_score': binary_dowty_instrument,
                                'normalized_binary_score': binary_dowty_instrument / len(dowty_instrument_config)
                            }
                            rows.append(row)
                            
    df = pd.DataFrame(rows)
    return df

def convert_subreddit_json_to_csv(subreddit_category):
    '''
    Given a subreddit category, load the corresponding labeled JSON file, convert to a DataFrame, and save as CSV.
    Additionally, produce the csv file needed for anthroscore.
    '''
    # load json
    with open(f'grouped-and-labeled-data/{subreddit_category}_labeled_data.json', 'r') as f:
        subreddit_data = json.load(f)

    # dump into a csv with sentence_id,sentence for anthroscore processing using pandas
    keys_and_sentences = {}
    for stc_id in subreddit_data.keys():
        keys_and_sentences[stc_id] = subreddit_data[stc_id]['sentence']
    df_sentences = pd.DataFrame(list(keys_and_sentences.items()), columns=['sentence_id', 'sentence'])
    df_sentences.to_csv(f'grouped-and-labeled-data/{subreddit_category}_for_anthroscore.csv', index=False)

    # now convert to dataframe and save as csv
    df = get_relevant_results_and_convert_to_df(subreddit_data, subreddit_category, all_possible_meaningful_arg_strs, reverse_aliases)
    df.to_csv(f'grouped-and-labeled-data/{subreddit_category}_labeled_data.csv', index=False)

    return df

def compute_bootstrapped_entity_scores_df(df, subreddit_category, num_resamples=10000, use_normalized=True):
    # for each property, get mean and 95% confidence interval per entity
    entity_scores = []
    entities = df['entity'].unique()
    properties = df['property'].unique()
    print(f'Bootstrapping entity scores for category: {subreddit_category}')
    for e in entities:
        e_df = df[df['entity'] == e]
        for p in properties:
            p_df = e_df[e_df['property'] == p]
            if len(p_df) == 0:
                continue
            mean_score = p_df[f'{"normalized_" if use_normalized else ""}logit_score'].mean()
            binary_mean_score = p_df[f'{"normalized_" if use_normalized else ""}binary_score'].mean()
            # bootstrap resampling for 95% CI
            resample_means = []
            binary_resample_means = []
            for _ in range(num_resamples):
                resample = p_df.sample(frac=1, replace=True)
                resample_means.append(resample[f'{"normalized_" if use_normalized else ""}logit_score'].mean())
                binary_resample_means.append(resample[f'{"normalized_" if use_normalized else ""}binary_score'].mean())
            n = len(p_df)
            lower_ci = np.percentile(resample_means, 2.5)
            upper_ci = np.percentile(resample_means, 97.5)
            lower_binary = np.percentile(binary_resample_means, 2.5)
            upper_binary = np.percentile(binary_resample_means, 97.5)
            entity_scores.append({'subreddit': subreddit_category, 'entity': e, 'n': n, 'property': p, 'mean_score': mean_score, 'lower_ci': lower_ci, 'upper_ci': upper_ci, 
                                  'binary_mean_score': binary_mean_score, 'binary_lower_ci': lower_binary, 'binary_upper_ci': upper_binary})
    scores_df = pd.DataFrame(entity_scores)
    scores_df.to_csv(f'grouped-and-labeled-data/{subreddit_category}_entity_scores.csv', index=False)
    print(f'Entity scores saved for subreddit category: {subreddit_category}')
    return

if __name__ == '__main__':
    '''
    Main python file to prepare data for analysis and visualization: score entities from silver-labeled data, compute bootstrapped means and cis.
    Run this file after the data has been labeled by the SPRL parser. This script is meant for the Reddit data.
    '''

    category_names = ['top_20', 'ai_companion', 'general_ai']

    dfs = []
    for subreddit_category in category_names:
        print(f'Scoring entities in category: {subreddit_category}')
        df = convert_subreddit_json_to_csv(subreddit_category)
        dfs.append((df, subreddit_category))
        # read in from file
        print(f'Loading scored entities for category: {subreddit_category}')
        df = pd.read_csv(f'grouped-and-labeled-data/{subreddit_category}_labeled_data.csv')
        dfs.append((df, subreddit_category))

    n_jobs = min(MAX_N_JOBS, len(dfs))
    print(f'Computing bootstrapped entity scores using {n_jobs} parallel jobs...')
    with multiprocessing.Pool(processes=n_jobs) as pool:
        pool.starmap(compute_bootstrapped_entity_scores_df, dfs)