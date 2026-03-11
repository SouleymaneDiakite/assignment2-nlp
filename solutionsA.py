"""Language modeling solutions for Assignment 2 (Python 3.12+)."""

import math
import collections
import nltk
import time

# Constants you need when filling the functions
START_SYMBOL = '*'
STOP_SYMBOL = 'STOP'
MINUS_INFINITY_SENTENCE_LOG_PROB = -1000

# TODO: IMPLEMENT THIS FUNCTION
# First, ensure you add proper docstrings to this function, and then implement it.
# Calculates unigram, bigram, and trigram probabilities given a training corpus
# training_corpus: is a list of the sentences. Each sentence is a string with tokens separated by spaces, ending in a newline character.
# This function outputs three python dictionaries, where the keys are tuples expressing the ngram and the value is the log probability of that ngram
def calc_probabilities(training_corpus: list[str]) -> tuple[dict, dict, dict]:
    """

    """
    tokens = []
    unigram_p = collections.defaultdict(float)
    bigram_p = collections.defaultdict(float)
    trigram_p = collections.defaultdict(float)
    unigram_c = collections.defaultdict(float)
    trigram_c = collections.defaultdict(float)
    bigram_c =  collections.defaultdict(float)

    for line in training_corpus:
        
        #The tokenizer used below is like the nltk WhitespaceTokenizer
        
        tokens = line.strip().split(' ') #(nltk.word_tokenize(line))
        
        tokens += [''+STOP_SYMBOL]
        
        for word in tokens:
            unigram_c[(word,)] += 1.0
                      
        tokens = [''+START_SYMBOL] + tokens
        
        bigram_tuples = (tuple(nltk.bigrams(tokens)))
                
        tokens = [''+START_SYMBOL] + tokens
        trigram_tuples = (tuple(nltk.trigrams(tokens)))
        
        for pair in bigram_tuples:
            bigram_c[pair] += 1.0
            
        for triple in trigram_tuples:
            trigram_c[triple] += 1.0
                         
    length = sum(unigram_c.values())
    print(str(length))
    
    for  key in unigram_c:
        unigram_p[key] = math.log(unigram_c[key]/length,2).real
    for key in bigram_c:
        if key[0] == START_SYMBOL:
            bigram_p[key] = math.log(bigram_c[key]/unigram_c[(STOP_SYMBOL,)],2).real
        else:	
            bigram_p[key] = math.log(bigram_c[key]/unigram_c[(key[0],)],2).real
    for keys in trigram_c:
        if keys[0] == START_SYMBOL and keys[1] == START_SYMBOL:
            trigram_p[keys] = math.log(trigram_c[keys],2).real - math.log(unigram_c[(STOP_SYMBOL,)],2).real
        else:	
            trigram_p[keys] = math.log(trigram_c[keys],2).real- math.log(bigram_c[(keys[0], keys[1])],2).real

    return unigram_p, bigram_p, trigram_p

# Prints the output for q1
# Each input is a python dictionary where keys are a tuple expressing the ngram, and the value is the log probability of that ngram
def q1_output(
        unigrams: dict[tuple[str], float],
        bigrams: dict[tuple[str, str], float],
        trigrams: dict[tuple[str, str, str], float],
        filename: str
    ) -> None:
    """ Write n-gram log probabilities to a file.
        Args:
            unigrams (dict[tuple[str], float]): Dict mapping unigram tuples to log probabilities.
            bigrams (dict[tuple[str, str], float]): Dict mapping bigram tuples to log probabilities.
            trigrams (dict[tuple[str, str, str], float]): Dict mapping trigram tuples to log probabilities.
            filename (str): Output file path.
        Returns:
            None.
    """
    # output probabilities
    outfile = open(filename, 'w')

    for unigram in sorted(unigrams.keys()):
        outfile.write('UNIGRAM ' + unigram[0] + ' ' + str(unigrams[unigram]) + '\n')

    for bigram in sorted(bigrams.keys()):
        outfile.write('BIGRAM ' + bigram[0] + ' ' + bigram[1]  + ' ' + str(bigrams[bigram]) + '\n')

    for trigram in sorted(trigrams.keys()):
        outfile.write('TRIGRAM ' + trigram[0] + ' ' + trigram[1] + ' ' + trigram[2] + ' ' + str(trigrams[trigram]) + '\n')

    outfile.close()


# TODO: IMPLEMENT THIS FUNCTION
# First, ensure you add proper docstrings to this function, and then implement it.
# Calculates scores (log probabilities) for every sentence
# ngram_p: python dictionary of probabilities of uni-, bi- and trigrams.
# n: size of the ngram you want to use to compute probabilities
# corpus: list of sentences to score. Each sentence is a string with tokens separated by spaces, ending in a newline character.
# This function must return a python list of scores, where the first element is the score of the first sentence, etc. 
def score(ngram_p: dict, n: int, corpus: list[str]) -> list[float]:
    """

    """
    scores: list[float] = []
    for sentence in corpus:
                
        tokens = []
        line_score = 0.0
        
        for i in range(3-n,2):
            tokens += [''+START_SYMBOL] 
        tokens = tokens + sentence.strip().split(' ') #(nltk.whitespaceTokenizer(sentence))
        tokens = tokens + [''+STOP_SYMBOL]
        
        #The number of n_grams is equal to the size of the sentence - n 
        #Here we add the 1 because the range does not get to the final value.
        for i in range(0,len(tokens)-n+1):
            key = ()
            #an inner loop to build the curent n_gram then fetch it's probability from the dictionary   
            for j in range(i,i+n):
                key += (tokens[j],)
            line_score += ngram_p.get((key),MINUS_INFINITY_SENTENCE_LOG_PROB) #The get method takes two arguments the key and the default incase key is not found. If key found it returns the value pointed to by that key
        
        scores.append(line_score)
        
    print(str(scores))
    
    return scores

# Outputs a score to a file
# scores: list of scores
# filename: is the output file name
def score_output(scores: list[float], filename: str) -> None:
    """Write sentence scores to a file.

    Args:
        scores: List of numeric scores.
        filename: Output file path.

    Returns:
        None.
    """
    outfile = open(filename, 'w')
    for score in scores:
        outfile.write(str(score) + '\n')
    outfile.close()

# TODO: IMPLEMENT THIS FUNCTION
# First, ensure you add proper docstrings to this function, and then implement it.
# Calculates scores (log probabilities) for every sentence with a linearly interpolated model
# Each ngram argument is a python dictionary where the keys are tuples that express an ngram and the value is the log probability of that ngram
# Like score(), this function returns a python list of scores
def linearscore(
        unigrams: dict[tuple[str], float],
        bigrams: dict[tuple[str, str], float],
        trigrams: dict[tuple[str, str, str], float],
        corpus: list[str]
    ) -> list[float]:
    """

    """
    scores: list[float] = []
    
    for sentence in corpus:
        tokens = sentence.strip().split(' ') #nltk.word_tokenize(sentence)
        tokens = [START_SYMBOL,START_SYMBOL] + tokens + [STOP_SYMBOL]
        mytrigrams = tuple(nltk.trigrams(tokens))

        total_prob = 0.0
        fail = False

        for trigram in mytrigrams:
            bigram = (trigram[1], trigram[2])
            unigram = (trigram[2], )

            if trigram in trigrams:
                trigram_prob = 2**trigrams[trigram]
            else:
                trigram_prob = 0.0
            if bigram in bigrams:
                bigram_prob = 2**bigrams[bigram]
            else:
                bigram_prob = 0.0
            if unigram in unigrams:
                unigram_prob = 2**unigrams[unigram]
            else:
                unigram_prob = 0.0

            prob = trigram_prob + bigram_prob + unigram_prob
            if prob == 0.0:
                fail = True
            else:
                total_prob += math.log(prob,2) + math.log(1.0/3.0, 2)

        if fail:
            scores.append(-1000)
        else:
            scores.append(total_prob.real)
            
    return scores

DATA_PATH = 'data/'
OUTPUT_PATH = 'output/'

# DO NOT MODIFY THE MAIN FUNCTION
def main():
    """Run all steps for Part A and write outputs."""
    # start timer
    start_time = time.perf_counter()

    # get data
    infile = open(DATA_PATH + 'Brown_train.txt', 'r')
    corpus = infile.readlines()
    infile.close()

    # calculate ngram probabilities (question 1)
    unigrams, bigrams, trigrams = calc_probabilities(corpus)

    # question 1 output
    q1_output(unigrams, bigrams, trigrams, OUTPUT_PATH + 'A1.txt')

    # score sentences (question 2)
    uniscores = score(unigrams, 1, corpus)
    biscores = score(bigrams, 2, corpus)
    triscores = score(trigrams, 3, corpus)

    # question 2 output
    score_output(uniscores, OUTPUT_PATH + 'A2.uni.txt')
    score_output(biscores, OUTPUT_PATH + 'A2.bi.txt')
    score_output(triscores, OUTPUT_PATH + 'A2.tri.txt')

    # linear interpolation (question 3)
    linearscores = linearscore(unigrams, bigrams, trigrams, corpus)

    # question 3 output
    score_output(linearscores, OUTPUT_PATH + 'A3.txt')

    # open Sample1 and Sample2 (question 5)
    infile = open(DATA_PATH + 'Sample1.txt', 'r')
    sample1 = infile.readlines()
    infile.close()
    infile = open(DATA_PATH + 'Sample2.txt', 'r')
    sample2 = infile.readlines()
    infile.close() 

    # score the samples
    sample1scores = linearscore(unigrams, bigrams, trigrams, sample1)
    sample2scores = linearscore(unigrams, bigrams, trigrams, sample2)

    # question 5 output
    score_output(sample1scores, OUTPUT_PATH + 'Sample1_scored.txt')
    score_output(sample2scores, OUTPUT_PATH + 'Sample2_scored.txt')

    # print total time to run Part A
    elapsed = time.perf_counter() - start_time
    print("Part A time: " + str(elapsed) + ' sec')

if __name__ == "__main__":
    main()
