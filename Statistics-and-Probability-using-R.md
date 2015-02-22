R is a popular programming language for statistical computing.  The power of R lies in its flexibility to act both as an object-oriented programming language and as a functional programming language.  The lexcial scoping rules and ability to dynamically load computations in memory in R give it a superior advantage for computation when compared to languages which do not have these features.  However R does have its drawback when working with very large data sets and this is often associated with the available memory.  In future posts, I'll go into ways to get around this problem and utilize R for "big data" or what I like to think of as very large, high-dimensional, high volume data sets.  It should be noted that R language uses C programming language in the background when it compiles.  This contrasts to Clojure, another functional programming language, which compiles using the Java Virtual Machine (JVM).  We will discuss in another post why the underlying compiler is also important when choosing high-level scripting languages for analysis on very large, high-dimensional data sets.

***


The first project in this set is a statistical analysis of z-scores for children in orphanages in a foreign country.  I will not provide a data set for you, but you can try using data from the World Health Organization to run this code on your own.  You'll find some comments in the code that explain my basic reasoning for using the particular statistical test I provided.

For this wiki-page we currently have the following projects:

1. [Project One Code: Analyze Z-scores in Boys & Girls in a Developing Nation](https://github.com/jddavis-100/Statistics-and-Machine-Learning/blob/gh-pages/non_parametric_analysis)