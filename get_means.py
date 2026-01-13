'''
Score entities from silver-labeled data and compute mean scores.
'''
import pandas as pd
import json

MAX_N_JOBS = 4

# Preliminaries and constants

########################################################################################################################

# Clusters and inferences
independent_existence_config = {'existed_before': True, 'existed_during': True, 'existed_after': True} 
dowty_instrument_config = {'instigation': True, 'volition': False, 'awareness': False, 'sentient': False, 'change_of_location': True}
all_proto_agent_entailments_config = {'instigation': True, 'volition': True, 'awareness': True, 'sentient': True, 'change_of_location': True, 'independent_existence': True} # dowty p. 578
dowty_experiencer_config = {'awareness': True, 'sentient': True, 'volition': False, 'instigation': False} # dowty p. 578


#################################################################################################################################################################

def get_relevant_results_and_convert_to_df(results, data_from, all_possible_meaningful_arg_strs, permissible_capitalization=None, reverse_aliases=None):
    '''
    Take SPRL JSON output and (1) filter to only include entities of interest, (2) calculate the cluster scores, and (3) convert to a DataFrame.

    results: dict, SPRL JSON output
    data_from: str, category name (or source of data)
    all_possible_meaningful_arg_strs: list of str, all argument strings to keep
    permissible_capitalization: list of str, argument strings allowed to have different capitalization
    reverse_aliases: dict, mapping from argument string to canonical entity name
    Returns: pd.DataFrame with columns: data_from, entity, sentence_id, predicate_id, argument_id, property, logit_score, normalized_logit_score, binary_score, normalized_binary_score
    '''
    rows = []
    for stc_id in results.keys():
        # Iterate thru preds and args
        if 'predicates' in results[stc_id].keys():
            for predicate_dict in results[stc_id]['predicates']:
                if 'arguments' in predicate_dict.keys():
                    for arg_dict in predicate_dict['arguments']:
                        if arg_dict['text'].lower() in all_possible_meaningful_arg_strs:
                            if permissible_capitalization is not None:
                                # Check for named entities
                                if arg_dict['text'].lower() != arg_dict['cased_text'] and arg_dict['text'] not in permissible_capitalization:
                                    # assume it's a named entity and skip
                                    continue
                            if reverse_aliases is None:
                                arg_dict['alias'] = arg_dict['text'].lower()
                            else:
                                arg_alias = reverse_aliases.get(arg_dict['text'].lower(), arg_dict['text'].lower())
                                arg_dict['alias'] = arg_alias
                            if data_from == 'gold':
                                property_logits = {property_dict['property']: int(property_dict['binary_prediction']) for property_dict in arg_dict['properties']}
                            else:
                                property_logits = {property_dict['property']: property_dict['raw_prediction'] for property_dict in arg_dict['properties']}
                            for p_ in property_logits.keys():
                                row = {
                                    'data_from': data_from,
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
                                'data_from': data_from,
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
                                'data_from': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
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
                                'data_from': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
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
                                'data_from': data_from, 'entity': arg_dict['alias'], 'sentence_id': stc_id, 'predicate_id': predicate_dict['position'], 'argument_id': arg_dict['position'],
                                'property': 'dowty_instrument', 'logit_score': dowty_instrument, 'normalized_logit_score': dowty_instrument / len([k for k,v in dowty_instrument_config.items() if v]),
                                'binary_score': binary_dowty_instrument,
                                'normalized_binary_score': binary_dowty_instrument / len(dowty_instrument_config)
                            }
                            rows.append(row)
                            
    df = pd.DataFrame(rows)
    return df

def convert_subreddit_json_to_csv(data_source, path, **kwargs):
    '''
    Given a subreddit name, load the corresponding labeled JSON file, convert to a DataFrame, and save as CSV.
    Additionally, produce the csv file needed for anthroscore.
    '''
    # load json
    with open(path, 'r') as f:
        silver_labeled_data = json.load(f)

    # dump into a csv with sentence_id,sentence for anthroscore processing using pandas
    keys_and_sentences = {}
    for stc_id in silver_labeled_data.keys():
        keys_and_sentences[stc_id] = silver_labeled_data[stc_id]['sentence']
    df_sentences = pd.DataFrame(list(keys_and_sentences.items()), columns=['sentence_id', 'sentence'])
    df_sentences.to_csv(f'data/grouped-and-labeled-data/{data_source}_for_anthroscore.csv', index=False)

    # now convert to dataframe and save as csv
    df = get_relevant_results_and_convert_to_df(silver_labeled_data, data_source, all_possible_meaningful_arg_strs, **kwargs)
    df.to_csv(f'data/grouped-and-labeled-data/{data_source}_labeled_data.csv', index=False)
    return df

def compute_mean_entity_scores_df(df, data_source, use_normalized=True):
    # for each property, get mean per entity
    entity_scores = []
    entities = df['entity'].unique()
    properties = df['property'].unique()
    print(f'Computing mean entity scores for data: {data_source}')
    for e in entities:
        e_df = df[df['entity'] == e]
        for p in properties:
            p_df = e_df[e_df['property'] == p]
            if len(p_df) == 0:
                continue
            mean_score = p_df[f'{"normalized_" if use_normalized else ""}logit_score'].mean()
            binary_mean_score = p_df[f'{"normalized_" if use_normalized else ""}binary_score'].mean()
            n = len(p_df)
            entity_scores.append({'data_source': data_source, 'entity': e, 'n': n, 'property': p, 'mean_score': mean_score, 
                                  'binary_mean_score': binary_mean_score})
    scores_df = pd.DataFrame(entity_scores)
    scores_df.to_csv(f'data/grouped-and-labeled-data/{data_source}_mean_entity_scores.csv', index=False)
    print(f'Mean entity scores saved for data source: {data_source}')
    return scores_df

if __name__ == '__main__':
    '''
    Main python file to prepare data for analysis and visualization: score entities from silver-labeled data, compute means.
    Run this file after the data has been labeled by the SPRL parser. This script is meant for the following datasets: acl, coha, gold (SPR1/SPR2)
    '''

    acl = True
    coha = True
    gold = True

    if gold:
        path = 'data/gold-sprl/relevant_gold_spr2_results.json'
        items_agg = pd.read_csv('data/agency-patiency-survey/items-agg.csv')
        entities = items_agg['item']
        all_possible_meaningful_arg_strs = entities.values.tolist()
        permissible_capitalization = ['japanese', 'god', 'father', 'mother', 'man', 'dad', 'mom', 'army', 'island', 'station']
        df = convert_subreddit_json_to_csv('gold', path, permissible_capitalization=permissible_capitalization)
        compute_mean_entity_scores_df(df, 'gold')
    
    if coha:
        path = 'data/coha-with-silver-sprl/coha_sample.json'
        items_agg = pd.read_csv('data/agency-patiency-survey/items-agg.csv')
        entities = items_agg['item']
        all_possible_meaningful_arg_strs = entities.values.tolist()
        permissible_capitalization = ['japanese', 'god', 'father', 'mother', 'man', 'dad', 'mom', 'army', 'island', 'station']
        df = convert_subreddit_json_to_csv('coha', path, permissible_capitalization=permissible_capitalization)
        compute_mean_entity_scores_df(df, 'coha')

    if acl:
        # aggregate results from anthroscore analysis on acl sentences
        anthro_entities_f = open('data/entity-lists/acl_entities.txt', 'r')
        anthroscore_entities = anthro_entities_f.readlines()
        anthroscore_entities = [a.strip() for a in anthroscore_entities]
        anthro_entities_f.close()
        aliases = {'llms': 'll ##ms',
            'llm': 'll ##m',
            'lms': 'l ##ms',
            'lm': 'l ##m',
            'gpt': ['gp ##t - 4', 'gp ##t ##4', 'gp ##t - 4 ##o', 'gp ##t - 3', 'gp ##t - 3 . 5', 
                    'gp ##t ##2', 'gp ##t ##3 . 5', 'gp ##t - 2', 'gp ##t', 'ins ##truct ##gp ##t'],
            'chatgpt': 'chat ##gp ##t',
            'chat-gpt': 'chat - gpt',
            'dataset': 'data ##set',
            'datasets': 'data ##set ##s',
            'chatbot': 'chat ##bot',
            'chatbots': 'chat ##bots',
            'queries': 'que ##ries',
            'tweet': 't ##wee ##t',
            'tweets': 't ##wee ##ts',
            'llama': ['ll ##ama', 'll ##ama ##2', 'll ##ama - 2', 'll ##ama - 3', 'll ##ama ##3', 'll ##ama - 7 ##b'],
            'olmo': 'ol ##mo',
            'gemma': ['gemma', 'gemma ##2'],
            'mistral': ['mist ##ral', 'mist ##ral - 7 ##b'],
            'claude': ['claude', 'claude ##2'],
            'qwen': ['q ##wen'],
            'lstm': ['l ##st ##m', 'bi ##ls ##tm'],
            'plm': ['pl ##m'],
            'parser': ['par ##ser'],
            'parsers': ['par ##ser ##s'],
            'transformer': 'transform ##er',
            'annotator': 'ann ##ota ##tor',
            'annotators': 'ann ##ota ##tors'}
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
        all_possible_meaningful_arg_strs.extend(anthroscore_entities)
        path = 'data/acl-with-silver-sprl/acl_sample.json'
        df = convert_subreddit_json_to_csv('acl', path, reverse_aliases=reverse_aliases)
        compute_mean_entity_scores_df(df, 'acl')
