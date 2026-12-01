# -*- coding: utf-8 -*-

"""
Package: iads
File: utils.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""


# Fonctions utiles
# Version de départ : Février 2026

# import externe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

# ------------------------ 

def genere_dataset_uniform(d, nc, binf=-1, bsup=1):
    """ int * int * float^2 -> tuple[ndarray, ndarray]
        Hyp: n est pair
        d: nombre de dimensions de la description
        nc: nombre d'exemples de chaque classe
        les valeurs générées uniformément sont dans [binf,bsup]
    """
    
    desc = np.random.uniform(binf, bsup, (2*nc, d))
    # ne pas oublier les np.array sinon pris comme une liste 
    
    labels = np.array([-1 for i in range (nc)] + [1 for i in range (nc)])
    return desc, labels


def genere_dataset_gaussian(positive_center, positive_sigma, negative_center, negative_sigma, nc):
    """ les valeurs générées suivent une loi normale
        rend un tuple (data_desc, data_labels)
    """
    # tirer ex classe -1 : 
    negatifs = np.random.multivariate_normal(negative_center, negative_sigma, nc)
    # tirer ex classe +1 : 
    positifs = np.random.multivariate_normal(positive_center, positive_sigma, nc)
    
    data_desc = np.concatenate([negatifs, positifs], axis = 0)
    
    #labels 
    data_labels = np.array([-1 for i in range(nc)] + [1 for i in range(nc)])
    
    return (data_desc, data_labels)


def plot2DSet(desc,labels,nom_dataset= "Dataset", avec_grid=True):    
    """ ndarray * ndarray * str * bool-> affichage
        nom_dataset (str): nom du dataset pour la légende
        avec_grid (bool) : True si on veut afficher la grille, False sinon
        la fonction doit utiliser la couleur 'red' pour la classe -1 et 'blue' pour la +1
    """

    # Extraction des exemples de classe -1:
    negatifs = desc[labels == -1]
    # Extraction des exemples de classe +1:
    positifs = desc[labels == +1]

    # Tracé de l'ensemble des exemples :
    plt.scatter(negatifs[:,0],negatifs[:,1],marker='o', color="red", label='classe -1') # 'o' rouge pour la classe -1
    plt.scatter(positifs[:,0],positifs[:,1],marker='x', color="blue", label='classe +1') # 'x' bleu pour la classe +1
    
    # Informations d'affichage :
    plt.title("data2")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    if (avec_grid) : 
        plt.grid()  # Grille: à mettre, ou pas
    
    # Visualisation du résultat
    plt.show()


def plot_frontiere(desc_set, label_set, classifier, step=30):
    """ desc_set * label_set * Classifier * int -> NoneType
        Remarque: le 4e argument est optionnel et donne la "résolution" du tracé: plus il est important
        et plus le tracé de la frontière sera précis.        
        Cette fonction affiche la frontière de décision associée au classifieur
    """
    mmax=desc_set.max(0)
    mmin=desc_set.min(0)
    x1grid,x2grid=np.meshgrid(np.linspace(mmin[0],mmax[0],step),np.linspace(mmin[1],mmax[1],step))
    grid=np.hstack((x1grid.reshape(x1grid.size,1),x2grid.reshape(x2grid.size,1)))
    
    # calcul de la prediction pour chaque point de la grille
    res=np.array([classifier.predict(grid[i,:]) for i in range(len(grid)) ])
    res=res.reshape(x1grid.shape)
    # tracer des frontieres
    # colors[0] est la couleur des -1 et colors[1] est la couleur des +1
    plt.contourf(x1grid,x2grid,res,colors=["darksalmon","skyblue"],levels=[-1000,0,1000])


def plot2DTrainTestSet(d_train,l_train, d_test,l_test, nom_dataset= "Dataset", avec_grid=True):    
    """ array * array array * array * str * bool-> affichage
        nom_dataset (str): nom du dataset pour la légende
        avec_grid (bool) : True si on veut afficher la grille, False sinon
        la fonction doit utiliser les couleurs suivantes:
        - pour les données d'apprentissage : la couleur 'red' pour la classe -1 et 'blue' pour la +1
        - pour les données de test : la couleur 'jaune' pour la classe -1 et 'verte' pour la +1
    """

    ###############################################
    neg_train = d_train[l_train == -1]
    pos_train = d_train[l_train == 1]
    neg_test = d_test[l_test == -1]
    pos_test = d_test[l_test == 1]

    plt.scatter(neg_train[:, 0], neg_train[:, 1], marker='o', color="red", label='classe -1')
    plt.scatter(pos_train[:, 0], pos_train[:, 1], marker='x', color="blue", label='classe +1')
    plt.scatter(neg_test[:, 0], neg_test[:, 1], marker = 'o', color = 'yellow', label = "classe -1 test")
    plt.scatter(pos_test[:, 0], pos_test[:, 1], marker = "x", color = "green", label = "classe +1 test")

    ###############################################
    
    # Informations d'affichage :
    plt.title(nom_dataset)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.grid(avec_grid)  # Grille: à mettre, ou pas

    # Visualisation du résultat
    plt.show()


def create_XOR(n, var):
    """ int * float -> tuple[ndarray, ndarray]
        Hyp: n et var sont positifs
        n: nombre de points voulus
        var: variance sur chaque dimension
    """
    neg1 = np.random.multivariate_normal([0, 1], [[var, 0], [0, var]], n)
    neg2 = np.random.multivariate_normal([1, 0], [[var, 0], [0, var]], n)
    pos1 = np.random.multivariate_normal([0, 0], [[var, 0], [0, var]], n)
    pos2 = np.random.multivariate_normal([1, 1], [[var, 0], [0, var]], n)

    points = np.concatenate([neg1, neg2, pos1, pos2], axis = 0)
    labels = np.concatenate([np.ones(2*n)*(-1), np.ones(2*n)])

    return (points, labels)


def genere_train_test(desc_set, label_set, n_pos, n_neg):
    """ permet de générer une base d'apprentissage et une base de test
        desc_set: array avec des descriptions
        label_set: array avec les labels correspondants
        n_pos: nombre d'exemples de label +1 à mettre dans la base d'apprentissage
        n_neg: nombre d'exemples de label -1 à mettre dans la base d'apprentissage
        Hypothèses: 
           - desc_set et label_set ont le même nombre de lignes)
           - n_pos et n_neg, ainsi que leur somme, sont inférieurs à n (le nombre d'exemples dans desc_set)
    """

    index_pos = random.sample([i for i in range(desc_set.shape[0]) if label_set[i] == 1], n_pos)     #n_pos index d'exemples aléatoires +1
    index_neg = random.sample([i for i in range(desc_set.shape[0]) if label_set[i] == -1], n_neg)     #n_neg index d'exemples aléatoires -1
    
    index_train = index_pos + index_neg                                             
    index_test = [i for i in range(desc_set.shape[0]) if i not in set(index_train)]
    
    train_desc = desc_set[index_train]
    train_label = label_set[index_train]
    test_desc = desc_set[index_test]
    test_label = label_set[index_test]

    return (train_desc, train_label), (test_desc, test_label)


def couts(desc, labels, poids):
    """
    renvoie la liste des coûts en fonction de:
    desc: un np array représentant une liste de descriptions
    labels: un np array de labels associés
    poids: un array représentant un eliste de poids
    condition :
        -desc et poids doivent avoir la même shape
    """
    les_scores = desc@poids.T
    prod_scores_labels = les_scores*labels[:, np.newaxis]
    elem_a_sommer = np.where(1 - prod_scores_labels > 0, 1 - prod_scores_labels, 0)

    return np.sum(elem_a_sommer, axis = 0)


#--------------------------------------------------------------------------------------------------------TME 9

def normalisation(df):
    df_normalise = pd.DataFrame(df)
    for colonne in df.columns:
        min = df[colonne].min()
        max = df[colonne].max()
        df_normalise[colonne] = (df[colonne] - min)/(max - min)
    return df_normalise
















































































































































