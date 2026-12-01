# -*- coding: utf-8 -*-

"""
Package: iads
File: evaluation.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""

# ---------------------------
# Fonctions d'évaluation de classifieurs

# import externe
import numpy as np
import pandas as pd
import copy
# ------------------------ 

def crossval(X, Y, n_iterations, iteration):
    #############
    premier_indice = (iteration*X.shape[0])//n_iterations
    dernier_indice_exclu = ((iteration + 1)*X.shape[0])//n_iterations
    Xtest = X[premier_indice : dernier_indice_exclu]
    Ytest = Y[premier_indice : dernier_indice_exclu]
    Xapp = np.concatenate([X[: premier_indice], X[dernier_indice_exclu :]])
    Yapp = np.concatenate([Y[: premier_indice], Y[dernier_indice_exclu :]])
    #############    
    return Xapp, Yapp, Xtest, Ytest


def crossval_strat(X, Y, n_iterations, iteration):
    #############
    X_pos = X[Y == 1]
    X_neg = X[Y == -1]
    Y_pos = Y[Y == 1]
    Y_neg = Y[Y == -1]

    premier_indice_pos = (iteration*len(Y_pos))//n_iterations
    dernier_indice_exclu_pos = ((iteration + 1)*len(Y_pos))//n_iterations
    premier_indice_neg = (iteration*len(Y_neg))//n_iterations
    dernier_indice_exclu_neg = ((iteration+1)*len(Y_neg))//n_iterations

    Xtest = np.concatenate([X_neg[premier_indice_neg : dernier_indice_exclu_neg],
                            X_pos[premier_indice_pos : dernier_indice_exclu_pos]])
    Ytest = np.concatenate([Y_neg[premier_indice_neg : dernier_indice_exclu_neg],
                            Y_pos[premier_indice_pos : dernier_indice_exclu_pos]])
    Xapp = np.concatenate([X_neg[: premier_indice_neg], X_neg[dernier_indice_exclu_neg :],
                           X_pos[: premier_indice_pos], X_pos[dernier_indice_exclu_pos :]])
    Yapp = np.concatenate([Y_neg[: premier_indice_neg], Y_neg[dernier_indice_exclu_neg :],
                           Y_pos[: premier_indice_pos], Y_pos[dernier_indice_exclu_pos :]])
    #############    
    return Xapp, Yapp, Xtest, Ytest


def validation_croisee(C, DS, nb_iter, verbose = False):
    """ Classifieur * tuple[array, array] * int -> tuple[ list[float], float, float]
        Arguments:
            - C (Classifieur): un classifieur déjà défini (mais pas entraîné) 
            - DS (tuple[array,array]: un tuple composé d'un dataset (data, labels)
            - nb_iter (int): nombre d'itérations à réaliser
            - verbose: pour dire si on veut afficher des messages au cours de l'exécution
        Retour: tuple[ list[float], float, float]
            - triplet contenant la liste des performances obtenues, la performance moyenne et l'écart type
    """
    perf = []
    X_cross = DS[0]
    Y_cross = DS[1]
    for i in range(nb_iter):
        Xapp, Yapp, Xtest, Ytest = crossval(X_cross, Y_cross, nb_iter, i)
        if verbose:
            print(f"Itération {i}")
        C_copie = copy.deepcopy(C)
        C_copie.train(Xapp, Yapp, stabilised = True)
        perf.append(C_copie.accuracy(Xtest, Ytest))
    
    taux_moyen, taux_ecart = analyse_perfs(perf)

    return perf, taux_moyen, taux_ecart


def analyse_perfs(L):
    """ L : liste de nombres réels non vide
        rend le tuple (moyenne, écart-type)
    """
    return (np.mean(L), np.std(L))   