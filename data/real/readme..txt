Real data sets used in the experiments
=======================================

Only Elec.arff and PAKDD.arff are stored in this repository. The other files are too large for the repository
and have to be downloaded and placed in this folder (data/real/) under the file names given below.

Original six data sets
----------------------
Due to other datasets large sizes, you can download them directly from this link, https://1drv.ms/f/c/4ff1421d3e15571b/IgBqhKxk1DCYRJJ7JQmcmjodAUmYfWppGaH9cVUgUZ9N9aw?e=a7e9uO

  Name        File                              Instances
  Elec        Elec.arff                            45,312   (in this repository)
  PAKDD       PAKDD.arff                           50,000   (in this repository)
  KDDCup      KDDCup.arff                         494,021
  Covertype   ForestCoverType.arff                581,012
  Insects     INSECTS-abrupt_imbalanced.arff      355,275
  CreditCard  creditcard.arff                     284,807

Six data sets added in the revision
-----------------------------------
These six files are taken unchanged from the benchmark of
  G. Aguiar, B. Krawczyk, A. Cano, "A survey on learning from imbalanced data streams: taxonomy, challenges,
  empirical study, and reproducible experimental framework".
Repository of the benchmark (GPL-3.0):  https://github.com/canoalberto/imbalanced-streams
Archive with the binary data sets (arff-datasets-binary.zip, linked from that repository):
  https://drive.google.com/file/d/1N90LJdFVK_Fy-Z3a45nY26PAiOZTQBsQ

  Name            File in the archive (same name here)   Instances
  GMSC            GMSC.arff                                150,000
  AmazonEmployee  amazon-employee.arff                      32,769
  Census          census.arff                              299,284
  Poker           poker-lsn-1-2vsAll.arff                  359,999
  Spam            SPAM.arff                                  9,324
  Twitter         twitter.arff                               9,090

The "Name" column is the display name passed to the runners, for example
  -s "census.arff:Census;GMSC.arff:GMSC"
