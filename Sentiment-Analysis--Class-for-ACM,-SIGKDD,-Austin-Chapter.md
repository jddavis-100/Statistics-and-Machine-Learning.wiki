### A Short Tutorial on Sentiment Analysis

Welcome!  We are going to have a bit of fun now doing some sentiment analysis in python.  We may not have perfect accuracy, but I will walk you through some basic steps.  

Sentiment analysis is an important Natural Language Processing and Machine Learning tool. It is currently being researched for use in some hospitals and doctors offices to help understand patient notes and interactions better. Sentiment analysis may also be a helpful tool for understanding patients who use type instead of speech to communicate. For references on the topic of sentiment analysis as they relate to health data, see the end of the tutorial.

### Getting Started

To get started we are going to set up our environment and import some useful modules or libraries.  We will be writing some brief custom functions, but its convenient to use these short-cuts as well. We start by importing the very basic and useful libraries for data analysis & visualization.  Later we will also be using more specialized libraries such as Natural Language Toolkit, that are designed for deep learning methods.  We are going to use some open-source code from a recent Kaggle competition found at: https://github.com/wendykan/DeepLearningMovies.  I have taken the liberty of changing a few lines here in there, but I feel Wendy & Angela deserve credit.  The commentary in this tutorial is all mine, as is our data set used to compare lyrics of two popular songs.  These are "Happy" by Pharrell Williams and "Ain't that Peculiar" by Marvin Gaye.


    import nltk
    import scipy as sc
    import seaborn as sb
    import sklearn as sk
    import numpy as np
    import pandas as pd
    import ggplot as ggplt
    import matplotlib as plt

#### The Overall Approach

Many sentiment analysis computations are built upon classification algorithms. There are different types of classifiers that can be used.  In simple terms two of these include (i) a binary classifier (something is a yes or no answer or a choice between two conditions), and (ii) the other is a multi-label classifier.  Multi-label classifiers, as their name suggests, allow you to classify text into more than one category.  In general I prefer multi-label classifiers, but since we are keeping it simple today, we will stick to binary classifiers.  Our classifiers will be "positive" or "negative". We are going to pair this technique with 'Bag of Words' and simple counts.  

*This notebook presents a simple Sentiment Analyses but in the powerpoint slides we briefly discuss:*

(1) Bayesian Probability Classification
(2) Word2Vec pseudo deep learning
(3) Recursive Neural Networks (Stanford University Natural Language Processing Library).

#### Part 1: Demonstrating Sentiment Analysis Using Movie Reviews and Part 1 of 3 of the Word2Vec Tutorial from Kaggle Competition

For the first part of the demonstration we will follow along from Kaggle.com competition 'Bag of Words Meets Bag of Popcorn' as well as using their data for our training set.  Here's where to get the data and original code.

Wendy's repo: https://github.com/wendykan

Kaggle tutorial: https://www.kaggle.com/c/word2vec-nlp-tutorial/data

After we demonstrate the technique following slightly modified open-source code from the Kaggle competition, we'll try it out on the lyrics of two popular songs.  


    #first we follow along with the Kaggle tutorial and train our movie data set
    #we will import training sets of data


    train = pd.read_csv("/Users/Work/Documents/SharableCode/Public.Data.Sets/KaggleWord2Vec/labeledTrainData.tsv", header=0, delimiter="\t", quoting=3)
    train.shape

    train.columns.values

    array(['id', 'sentiment', 'review'], dtype=object)

We can see that the training set we were provided has the movie id, a sentiment score and the actual review. Our test data has exactly the same format, but no sentiment score.  Now we will see what the review paragraph looks like.  We will be processing two sets of music lyrics in a similar way using our built and tuned algorithm.


    print train["review"][25]

    "Looking for Quo Vadis at my local video store, I found this 1985 version that looked interesting. Wow! It was amazing! Very much a Ken Russell kind of film -quirky, stylized, very artistic, and of course \"different.\" Nero was presented not so much as evil incarnate, but as a wacky, unfulfilled emperor who would rather have had a circus career. He probably wondered why on earth he was put in the position of \"leading\" an empire -it wasn't much fun, and fun is what he longed for. Klause Maria Bandaur had a tremendous time with this role and played it for all it was worth. Yes, Nero persecuted the Christians with a vengeance; one of many who did so. At one point one of his henchmen murmurs: \"No one will ever understand we were simply protecting ourselves.\" He got that right."

Much of the time data we downloaded from the scrape from the web isn't clean, i.e. it has tags we don't need.  So we take a few moments to clean up the html tags in this data.  Our song data is simple text csv files so no need to clean them. So the Beautiful Soup library will be used to clean and do some data preprocessing on the original training data which was from a web-scrape.  In other words, if you scraped your data in html format you will need to do some clean-up.  Beautiful soup works nicely for that.  Cleaning up the input will also make parsing words easier and more accurate.


    import bs4
    from bs4 import BeautifulSoup


    print example1.get_text()

    "Looking for Quo Vadis at my local video store, I found this 1985 version that looked interesting. Wow! It was amazing! Very much a Ken Russell kind of film -quirky, stylized, very artistic, and of course \"different.\" Nero was presented not so much as evil incarnate, but as a wacky, unfulfilled emperor who would rather have had a circus career. He probably wondered why on earth he was put in the position of \"leading\" an empire -it wasn't much fun, and fun is what he longed for. Klause Maria Bandaur had a tremendous time with this role and played it for all it was worth. Yes, Nero persecuted the Christians with a vengeance; one of many who did so. At one point one of his henchmen murmurs: \"No one will ever understand we were simply protecting ourselves.\" He got that right."


The 're' library has tools to modify regular expressions, much like those found in Perl.  Perl is a programming language frequently used to design web-sites and which has influenced newer programming languages which use regular expressions.  We use this tool-kit to remove punctuation which we don't need for our analysis.


    import re
    
    letters_only = re.sub("[^a-zA-Z]",
                         " ",
                         example1.get_text())
    print letters_only

     Looking for Quo Vadis at my local video store  I found this      version that looked interesting  Wow  It was amazing  Very much a Ken Russell kind of film  quirky  stylized  very artistic  and of course   different    Nero was presented not so much as evil incarnate  but as a wacky  unfulfilled emperor who would rather have had a circus career  He probably wondered why on earth he was put in the position of   leading   an empire  it wasn t much fun  and fun is what he longed for  Klause Maria Bandaur had a tremendous time with this role and played it for all it was worth  Yes  Nero persecuted the Christians with a vengeance  one of many who did so  At one point one of his henchmen murmurs    No one will ever understand we were simply protecting ourselves    He got that right  



    lower_case = letters_only.lower()
    words = lower_case.split()


    import nltk
    nltk.download() #download and update the corpa and texts

    showing info http://www.nltk.org/nltk_data/


    True

    from nltk.corpus import stopwords


    #remove the stopwords
    words = [w for w in words if not w in stopwords.words("english")]
    print words

    [u'looking', u'quo', u'vadis', u'local', u'video', u'store', u'found', u'version', u'looked', u'interesting', u'wow', u'amazing', u'much', u'ken', u'russell', u'kind', u'film', u'quirky', u'stylized', u'artistic', u'course', u'different', u'nero', u'presented', u'much', u'evil', u'incarnate', u'wacky', u'unfulfilled', u'emperor', u'would', u'rather', u'circus', u'career', u'probably', u'wondered', u'earth', u'put', u'position', u'leading', u'empire', u'wasn', u'much', u'fun', u'fun', u'longed', u'klause', u'maria', u'bandaur', u'tremendous', u'time', u'role', u'played', u'worth', u'yes', u'nero', u'persecuted', u'christians', u'vengeance', u'one', u'many', u'one', u'point', u'one', u'henchmen', u'murmurs', u'one', u'ever', u'understand', u'simply', u'protecting', u'got', u'right']


#### Preprocessing with review_to_words function: adding some structure to unstructured text data

The objectives of this step include:
  1. Remove HTML tags and unnecessary regular expressions
  2. Remove any remaining non-letters
  3. Convert words to lower case & split into individual words (not phrases)
  4. Convert the words to a set which is faster for searching compared to a list
  5. Remove stop words
  6. Join the words back into one string with each word separated by a space
  7. Return the result of our analysis.
    
After this process, we have some semi-structured dataset to analyze.  The function code is below is written to make data processing easier and our loop function code more efficient. (see my comments and original comments).


    def review_to_words(raw_review):
        review_text = BeautifulSoup(raw_review).get_text()
        letters_only = re.sub("[^a-zA-Z]", " ", review_text)
        words = letters_only.lower().split()
        stops = set(stopwords.words("english"))
        meaningful_words = [w for w in words if not w in stops]
        return( " ".join( meaningful_words))


    clean_review = review_to_words( train["review"][25])
    print clean_review

    looking quo vadis local video store found version looked interesting wow amazing much ken russell kind film quirky stylized artistic course different nero presented much evil incarnate wacky unfulfilled emperor would rather circus career probably wondered earth put position leading empire wasn much fun fun longed klause maria bandaur tremendous time role played worth yes nero persecuted christians vengeance one many one point one henchmen murmurs one ever understand simply protecting got right


    num_reviews = train["review"].size
    clean_train_reviews = []
    for i in xrange( 0, num_reviews ):
        clean_train_reviews.append( review_to_words( train["review"][i]))

Our next steps include taking our new semi-structured dataset and representing it as numbers, which can be fed into our machine learning algorithms.  Converting the words to numbers allows us to categorize them as features.  To do this we will use an approach called Bag of Words.  Bag of words learns the vocabulary from the documents and then uses a counting mechanism to determine the numerical vector representing that sentence or phrase. The feature extraction tools are from scikit-learn.  We are using a high dimensional approach because our features are words, and are relatively non-complex vectors.  In computational terms this means its a sparse matrix because most of the words will not show up in the dataset or review with a high frequency.  If features are more complex, or expected to show up with higher frequency, then its a good idea to reduce the dimensionality of the data.  Please see my Practical Machine Learning with Exercise Data for an example of using practical approaches to reducing data dimensionality.


    print "Creating the bag of words...\n"
    from sklearn.feature_extraction.text import CountVectorizer

    Creating the bag of words...
    
    vectorizer = CountVectorizer(analyzer="word", tokenizer = None, preprocessor = None, stop_words = None, max_features = 5000)


    #now we will start to create the features on our training data
    #then create an array for further analysis
    train_data_features = vectorizer.fit_transform(clean_train_reviews)
    train_data_features = train_data_features.toarray()


    print train_data_features.shape

    (25000, 5000)


We now have a bag-of-words training data set with 5000 features and 25,000 rows.  We can take one last look at the vocabulary and then start training our model using a Random Forest algorithm.


    vocab = vectorizer.get_feature_names()
    #to make a plot of the vocabulary words you could consider using Seaborn and visualize the frequency of each word using a heat map -- a tutorial for another day!

    #dist = np.sum(train_data_features, axis=0)
    #for tag, count in zip(vocab, dist):
    #    print count, tag


    #Random Forest Classifer
    print "Training the random forest algorithm..."
    from sklearn.ensemble import RandomForestClassifier
    
    forest = RandomForestClassifier(n_estimators = 100)
    
    #Fit the forest to the training set, using the bag of words as features and the sentiment labels as the response variables
    
    forest = forest.fit( train_data_features, train["sentiment"])

    Training the random forest algorithm...

#### Part II: Determining whether a song is Positive or Negative Overall

Now we'll try out the model we just created as a way to categorize on the lyrics to the song "Happy" from Pharell Williams and "Ain't That Peculiar" from Marvin Gaye.  Both songs have upbeat tempos so we are comparing words, not tempo or scale. Although we did not use music lyrics to train the algorithm, it may still do fine at categorizing our lyrics.  Data sets of music lyrics do exist. See the reference section for suggestions.  You can also create your own using a web-scraper like 'scrapy' and data clean-up.


    aintThatPeculiar = pd.read_csv("/Users/Work/Documents/Public.Data.Sets/musicLyrics/aintThatPeculiar.csv", header=0, delimiter="\t")
    HappyPharrellWilliams = pd.read_csv("/Users/Work/Documents/Public.Data.Sets/musicLyrics/Happy.csv", header=0, delimiter=',')

Okay, now that we just went over some details, let's import some data.  We are going to use a familiar song as our benchmark for sentiment on the positive side of the scale called, "Happy" by Pharell Williams.  See Pharell William's video here: https://youtu.be/y6Sxv-sUYtM.  Marvin Gaye's 1965 hit Ain't That Peculiar can be seen here: https://youtu.be/JaPl_mmmHnY.  The lyrics have also been placed in a text file for analysis. Both songs have upbeat, fast rhythms and are written in Major scales, so if you aren't listening to the lyrics you might think both are upbeat.  The lyrcis have been placed in a text file that is structured exactly the same as the movie review files. 

*Let's see how they go head-to-head as positive or negative based on lyrics!  In this test we have labeled 0 as being a positive song and 1 as being a negative song!*  


    import nltk.data
    from nltk.tokenize import RegexpTokenizer
    from nltk.corpus import stopwords

    #Open source code kindly provided by Angela 
    # Read the test data
    test = pd.read_csv("/Users/Work/Documents/SharableCode/Public.Data.Sets/KaggleWord2Vec/songs.csv", header=0)
    
    # Verify that there are 25,000 rows and 2 columns
    print test.shape
    
    # Create an empty list and append the clean reviews one by one
    num_reviews = len(test["review"])
    clean_test_reviews = [] 
    
    print "Cleaning and parsing the test set movie reviews...\n"
    for i in xrange(0,num_reviews):
        if( (i+1) % 1000 == 0 ):
            print "Review %d of %d\n" % (i+1, num_reviews)
        clean_review = review_to_words( test["review"][i] )
        clean_test_reviews.append( clean_review )
    
    # Get a bag of words for the test set, and convert to a numpy array
    test_data_features = vectorizer.transform(clean_test_reviews)
    test_data_features = test_data_features.toarray()
    
    # Use the random forest to make sentiment label predictions
    result = forest.predict(test_data_features)
    
    print result
    
    # Copy the results to a pandas dataframe with an "id" column and
    # a "sentiment" column
    output = pd.DataFrame( data={"id":test["id"], "sentiment":result} )
    
    print output
    
    # Use pandas to write the comma-separated output file
    output.to_csv( "/Users/Work/Documents/SharableCode/Public.Data.Sets/KaggleWord2Vec/Bag_of_Words_model.csv", index=False, quoting=3 )

    (2, 2)
    Cleaning and parsing the test set movie reviews...
    
    [1 0]
           id  sentiment
    0  "1_01"          1
    1  "1_02"          0

The results are in!  It looks like our first song, id 1_01, Marvin Gaye's "Ain't That Peculiar" scores as negative overall.  No surprise, "Happy", id 1_02 scores as positive.  You can try this out on a million song music collection called the musicXMatch (see listing below) but keep in mind you'll need to do some data reformatting.  So next time you want some mood music, think about trying for some upbeat lyrics. 

Sentiment analysis is important in healthcare for a number of reasons.  For example patients with chronic conditions like cancer can be prone to depressions as co-morbid conditions.  A depression can interfere with patient adherence to treatment regimens.  But picking up a mild depression in an office visit or from a survey can be tricky.  Sentiment analysis is another tool physicians can use to help detect a problem like this early.  Numerous other examples of the use of Sentiment Analysis in healthcare exist, including improving patient satisfaction with care provided.

#### References on Clinical Uses of Sentiment Analysis:

(1) "Retrieving Attitudes: Sentiment Analysis from Clinical Narratives", Y. Deng, M. Stoehr, and K. Denecke.  MedIR 2014.

(2) "Use of Sentiment Analysis for Capturing Patient Experience From Free-Text Comments Posted Online", F. Greaves, D. Ramirez-Cano, C. Millett, A. Darzi, and L Donaldson. J Med Internet Res. 2013 Nov; 15(11): e239.

(3) "Sentiment Analysis in Clinical Settings: New Opportunities and Challenges", K. Denecke & Y. Deng, Artif Intell Med. 2015. (Review)

#### References for ML in Python:

(1) Machine Learning in Python: Essential Techniques for Predictive Analysis, Author: Michael Bowles. Publisher: John Wiley & Sons, Inc. 2015

(2) Building Machine Learning Systems with Python, Second Edition.  Authors: Luis Pedro Coelho & Willi Richert. Publisher: Packt Publishing, 2015.

#### Publication associated with the dataset: 

Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. "Learning Word Vectors for Sentiment Analysis." The 49th Annual Meeting of the Association for Computational Linguistics (ACL 2011).

#### Million Lyric Music Dataset - consider using for this tutorial!

The musiXmatch Million Song Dataset: http://labrosa.ee.columbia.edu/millionsong/musixmatch

#### Reference: 

T Bertin-Mahieux, D Ellis, B Whitman and P Lamere. "The Million Song Dataset", Proceedings of the 12th International Conference on Music Information Retrieval (ISMIR) 2011.

#### Footnote: ####

Please note that we are using Python 2.7.  I have not had any difficulties using Python 3.4 for these types of analyses, and prefer its handing of numerical accuracy.  However to ensure everyone can enjoy doing the tutorial, we'll stick to 2.7.  With very minor changes you can run this tutorial in 3.4.

To obtain the datasets for this please join Kaggle.com and take the 'Bag of Words Meets Bag of Popcorn' challenge.  I have not uploaded the dataset.  Alternatively you can use a web-scraping application such as "Scrapy" to create your own training dataset, or the Rotten Tomatos API.

The code used for this tutorial is modified from open-source code.  The mention of Kaggle does not mean that Kaggle has reviewed or endorsed this analysis or tutorial.