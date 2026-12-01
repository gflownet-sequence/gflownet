'''
Types of analyses:
1. Distribution of longest common subsequence (i.e. what creates the reward)
2. Distribution of where the longest common subsequence occurs in high scoring rewards
'''
# analyze the positionless dna sequence data
def longest_common_substring(s1: str, s2: str) -> int:
    """
    Finds the length of the longest common substring between two strings.
    """
    import numpy as np
    L = np.zeros((len(s1) + 1, len(s2) + 1), dtype=int)
    longest = 0.0
    
    longest_index = 0
    
    traceback = np.zeros((len(s1) + 1, len(s2) + 1, 2), dtype=int)
    # essentially an adaptation of needleman wunsch
    for i in range(1, len(s1) + 1):
        for j in range(1, len(s2) + 1):
            if s1[i - 1] == s2[j - 1]:
                L[i][j] = L[i - 1][j - 1] + 1
                if L[i][j] >= longest:
                    longest = L[i][j]
                    longest_index = j
                    traceback[i][j] = (i - 1, j - 1)
            else:
                L[i][j] = 0
    
    # now let's print the traceback to see the longest common substring
    i, j = np.unravel_index(np.argmax(L), L.shape)
    longest_substring = ""
    while L[i][j] != 0:
        longest_substring = s1[i - 1] + longest_substring
        i, j = traceback[i][j]
    return longest, longest_index, longest_substring

def lengths_barplot(eval_df, output_dir):
    import matplotlib.pyplot as plt

    # let's do the lengths of the longest common substring
    lengths = eval_df['longest_common_substring_length'].value_counts().sort_index()
    lengths.plot(kind='bar', color='skyblue')
    plt.xlabel('Length of Longest Common Substring')
    plt.ylabel('Count')
    plt.title('Distribution of Longest Common Substring Lengths')
    plt.savefig(f'{output_dir}/longest_common_substring_length_distribution.png')
    plt.close()

def end_index_barplot(eval_df, output_dir):
    import matplotlib.pyplot as plt

    # let's do the end index of the longest common substring
    end_indices = eval_df['longest_common_substring_end_index'].value_counts().sort_index()
    end_indices.plot(kind='bar', color='salmon')
    plt.xlabel('End Index of Longest Common Substring')
    plt.ylabel('Count')
    plt.title('Distribution of Longest Common Substring End Indices')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/longest_common_substring_end_index_distribution.png')
    plt.close()

if __name__ == '__main__':
    # create an argparser for the different analyses we want to do
    import argparse
    parser = argparse.ArgumentParser()
    
    # important io parameters
    parser.add_argument('--eval_csv', type=str, default=None, help='Path to the evaluation CSV file')
    parser.add_argument('--output_dir', type=str, default='analysis_output', help='Directory to save analysis results')
    
    # # add a different eval csv to compare against
    # parser.add_argument('--compare_eval_csv', type=str, default=None, help='Path to another evaluation CSV file to compare against')
    args = parser.parse_args()

    # read the evaluation CSV file
    import pandas as pd
    eval_df = pd.read_csv(args.eval_csv)

    # let's convert all the readable to strip away their spaces
    eval_df['readable'] = eval_df['readable'].str.replace(" ", "")

    substring_match = "ACGT"

    # let's create two extra columns for the longest common substring and
    # its starting position
    # let's iterate over eval_df
    for index, row in eval_df.iterrows():
        lcs_length, lcs_index, lcs_substring = longest_common_substring(substring_match, row['readable'])
        eval_df.at[index, 'longest_common_substring_length'] = lcs_length
        eval_df.at[index, 'longest_common_substring_substring'] = lcs_substring
        eval_df.at[index, 'longest_common_substring_end_index'] = lcs_index

    top_length = eval_df['longest_common_substring_length'].max()
    top_eval = eval_df[eval_df['longest_common_substring_length'] == top_length]

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    lengths_barplot(eval_df, args.output_dir)
    end_index_barplot(top_eval, args.output_dir)
