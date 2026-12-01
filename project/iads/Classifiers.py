# -*- coding: utf-8 -*-

"""
Package: iads
File: Classifiers.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""

# Classfieurs implémentés en LU3IN026
# Version de départ : Février 2026

# Import de packages externes

import numpy as np
import pandas as pd

import copy

from abc import ABC, abstractmethod

# ---------------------------

class Classifier(ABC):
    """ Classe (abstraite) pour représenter un classifieur
        Attention: cette classe est ne doit pas être instanciée.
    """
    nombre_crees: int = 0  # Variable de classe pour compter le nombre de classifiers créés
    
    def __init__(self, input_dimension):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
            Hypothèse : input_dimension > 0
        """
        Classifier.nombre_crees += 1
        self.__ident = Classifier.nombre_crees  # identifiant du classifieur (unique)
        self.__dimension = input_dimension
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return f'Classifier #{self.__ident} (d{self.__dimension})'
        
    @abstractmethod
    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        pass

    
    def get_dimension(self):
        """accesseur pour la dimension
        """
        return self.__dimension
    @abstractmethod
    def score(self,x) -> float:
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        pass
    
    @abstractmethod
    def predict(self, x) -> int:
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        pass

    def accuracy(self, desc_set, label_set) -> float:
        """ rend le taux d'exemples bien classés dans le dataset
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """
        p = np.apply_along_axis(self.predict, 1, desc_set)
        # comparer avec label 
        res = np.where(p == label_set, 1, 0)
        
        return np.sum(res)/len(p)

#---------------------------------------------------------------------------------------------- Classifieur plus proches voisins

class ClassifierKNN(Classifier):
    """ Classe pour représenter un classifieur par K plus proches voisins.
        Cette classe hérite de la classe Classifier
    """
    def __init__(self, input_dimension, k):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension d'entrée des exemples
                - k (int) : nombre de voisins à considérer
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__k= k
        self.__desc_set= None
        self.__labels_set= None

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return super().__str__() +  f"et nombre de voisins :  {self.__k}"

    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        self.__desc_set = desc_set
        self.__labels_set = label_set

    def score(self,x) -> float:
        """ rend la proportion de +1 parmi les k ppv de x (valeur réelle)
            x: une description : un ndarray
        """
        dist = np.array([np.linalg.norm(x-y) for y in self.__desc_set])
        
        index_dist_triees = dist.argsort()[:self.__k]
        k_labels = self.__labels_set[index_dist_triees]
        p = k_labels[k_labels == 1].size/self.__k
        return 2*(p - 0.5)
    
    def predict(self, x) -> int:
        """ rend la prediction sur x (-1 ou +1)
            x: une description : un ndarray
        """
        if(self.score(x) < 0):
            return -1
        else:
            return 1

#---------------------------------------------------------------------------------------------------- Classifieur linéaire

class ClassifierKNN_MC(Classifier):
    """ Classe pour représenter un classifieur par K plus proches voisins.
        Cette classe hérite de la classe Classifier
    """
    def __init__(self, input_dimension, k):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension d'entrée des exemples
                - k (int) : nombre de voisins à considérer
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__k= k
        self.__desc_set= None
        self.__labels_set= None

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return super().__str__() +  f"et nombre de voisins :  {self.__k}"

    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        self.__desc_set = desc_set
        self.__labels_set = label_set

    def score(self,x) -> float:
        """ rend la proportion de +1 parmi les k ppv de x (valeur réelle)
            x: une description : un ndarray
        """
        dist = np.apply_along_axis(np.linalg.norm, 1,  self.__desc_set - x)
        
        index_dist_triees = dist.argsort()[:self.__k]
        k_labels = self.__labels_set[index_dist_triees]
        return classe_majoritaire(k_labels)
    
    def predict(self, x) -> int:
        """ rend la prediction sur x (-1 ou +1)
            x: une description : un ndarray
        """
        return self.score(x)

#--------------------------------------------------------------------------------------------------

class ClassifierLineaireRandom(Classifier):
    """ Classe pour représenter un classifieur linéaire aléatoire
        Cette classe hérite de la classe Classifier
    """
    
    def __init__(self, input_dimension):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)
        w = np.random.uniform(-1, 1, self.get_dimension())
        self.__w = w/np.linalg.norm(w)
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return super().__str__() + f"Vecteur des poids: {self.__w}"
     
    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        print("Pas d'apprentissage pour ce classifieur")

    def score(self,x) -> float:
        """ rend la proportion de +1 parmi les k ppv de x (valeur réelle)
            x: une description : un ndarray
        """
        return x@self.__w
    
    def predict(self, x) -> int:
        """ rend la prediction sur x (-1 ou +1)
            x: une description : un ndarray
        """
        if (self.score(x) < 0):
            return -1
        else:
            return 1

#---------------------------------------------------------------------------------------------------------- Classifieur perceptron TME3

class ClassifierPerceptronTME3(Classifier):
    """ Perceptron de Rosenblatt
    """
    def __init__(self, input_dimension, learning_rate=0.01, init=True, verbose=False ):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (>0)
                - learning_rate (par défaut 0.01): epsilon
                - init est le mode d'initialisation de w: 
                    - si True (par défaut): initialisation à 0 de w,
                    - si False : initialisation par tirage aléatoire de valeurs petites
                - verbose: pour dire si on veut afficher la valeur d'initialisation
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__learning_rate = learning_rate
        if init:
            self.__w = np.zeros(input_dimension)
        else:
            self.__w = (np.random.random(input_dimension)*2 - 1)*0.001
        
        self.__allw = [self.__w.copy()]

        if verbose:
            print(f"{super().__str__()}: TME3 initialisation (learning rate= {self.__learning_rate}) w= {self.__w}")

    def get_allw(self):
        """
        accesseur pour la liste des __w
        """ 
        return self.__allw

    def train_step(self, desc_set, label_set, stabilised = False):
        """ Réalise une unique itération sur tous les exemples du dataset
            donné en prenant les exemples aléatoirement.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
        """        
        if stabilised:
            sauvegarde_desc_set = desc_set.copy()
            np.random.shuffle(sauvegarde_desc_set)
            for x in sauvegarde_desc_set:
                if self.score(x)*label_set[(desc_set == x)[:, 0]] < 1:
                    self.__w += (label_set[(desc_set == x)[:, 0]]-self.score(x))*self.__learning_rate*x
                    self.__allw.append(self.__w.copy())

        else:
            sauvegarde_desc_set = desc_set.copy()
            np.random.shuffle(sauvegarde_desc_set)
            for x in sauvegarde_desc_set:
                if self.predict(x) != label_set[(desc_set == x)[:, 0]]:
                    self.__w += label_set[(desc_set == x)[:, 0]]*self.__learning_rate*x
                    self.__allw.append(self.__w.copy())
      
     
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return f"{super().__str__()}: TME3 initialisation (learning rate= {self.__learning_rate}) w= {self.__w}"

    def train(self, desc_set, label_set, nb_max=100, seuil=0.001, stabilised = False,verbose=False):
        """ Apprentissage itératif du perceptron sur le dataset donné.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
                - nb_max (par défaut: 100) : nombre d'itérations maximale
                - seuil (par défaut: 0.001) : seuil de convergence
                - verbose (par défaut: False): affichage de messages d'information
            Retour: la fonction rend une liste
                - liste des valeurs de norme de différences
        """        

        nb_iter = 1
        w = self.__w.copy()
        self.train_step(desc_set, label_set, stabilised)
        norme = np.sum(np.abs(w - self.__w))
        liste_diff = [norme]
        while((nb_iter < nb_max) and (norme > seuil)):
            w = self.__w.copy()
            self.train_step(desc_set, label_set, stabilised)
            norme = np.sum(np.abs(w - self.__w))
            nb_iter += 1
            liste_diff.append(norme)

        if verbose:
            print(f"train {self} : {nb_iter} appels à train_step")

        return liste_diff
    
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        return self.__w@x
    
    def predict(self, x):
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        if self.score(x) < 0:
            return -1
        else:
            return 1

#------------------------------------------------------------------------------------------- Classifieur Perceptron final

class ClassifierPerceptron(Classifier):
    """ Perceptron de Rosenblatt
    """
    def __init__(self, input_dimension, learning_rate=0.01, init=True, verbose=False ):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (>0)
                - learning_rate (par défaut 0.01): epsilon
                - init est le mode d'initialisation de w: 
                    - si True (par défaut): initialisation à 0 de w,
                    - si False : initialisation par tirage aléatoire de valeurs petites
                - verbose: pour dire si on veut afficher la valeur d'initialisation
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        ########### A COMPLETER ###################
        self.__learning_rate = learning_rate

        if init:
            self.__w = np.zeros(input_dimension+1)
        else:
            self.__w = (np.random.random(input_dimension)*2 - 1)*0.00001
            self.__w = np.append(self.__w, (np.random.rand()*2-1)*0.00001)

        self.__allw = [self.__w.copy()]
        ###########################################
        if verbose:
            print(f"{super().__str__()}: initialisation (learning rate= {self.__learning_rate}) w= {self.__w}")

    def augmente(x):
        """
        ajoute au np.array x un -1 à la fin
        """
        if x.ndim <= 1:
            return np.append(x, -1)
        else:
            ajout = np.full((x.shape[0], 1), -1)
            return np.concatenate([x, ajout], axis = 1)

    def __augmente(self, x):
        return ClassifierPerceptron.augmente(x)

    def train_step(self, desc_set, label_set, stabilised = False):
        """ Réalise une unique itération sur tous les exemples du dataset
            donné en prenant les exemples aléatoirement.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
                - stabilised: boolean pour dire si on veut la variante stabilisée (par défaut: False)
        """        
        if stabilised:
            sauvegarde_desc_set = np.concatenate([label_set.copy().reshape((len(label_set), 1)), desc_set.copy()], axis = 1)
            np.random.shuffle(sauvegarde_desc_set)
            for i in range(len(sauvegarde_desc_set)):
                if self.score(sauvegarde_desc_set[i, 1:])*sauvegarde_desc_set[i, 0] < 1:
                    self.__w += sauvegarde_desc_set[i, 0]*self.__learning_rate*self.__augmente(sauvegarde_desc_set[i, 1:])
                    self.__allw.append(self.__w.copy())

        else:
            sauvegarde_desc_set = desc_set.copy()
            np.random.shuffle(sauvegarde_desc_set)
            for x in sauvegarde_desc_set:
                if self.predict(x) != label_set[(desc_set == x).all(axis = 1)][0]:
                    self.__w += label_set[(desc_set == x)[:, 0]]*self.__learning_rate*self.__augmente(x)
                    self.__allw.append(self.__w.copy())
      
    def get_allw(self):
        """
        accesseur pour la liste des __w
        """ 
        return self.__allw

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return f"{super().__str__()}: initialisation (learning rate= {self.__learning_rate}) w= {self.__w}"

    def train(self, desc_set, label_set, nb_max=100, seuil=0.001, stabilised = False, verbose=False):
        """ Apprentissage itératif du perceptron sur le dataset donné.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
                - nb_max (par défaut: 100) : nombre d'itérations maximale
                - seuil (par défaut: 0.001) : seuil de convergence
                - stabilised: boolean pour dire si on veut la variante stabilisée (par défaut: False)
                - verbose (par défaut: False): affichage de messages d'information
            Retour: la fonction rend une liste
                - liste des valeurs de norme de différences
        """        

        nb_iter = 1
        w = self.__w.copy()
        self.train_step(desc_set, label_set, stabilised)
        norme = np.sum(np.abs(w - self.__w))
        liste_diff = [norme]
        while((nb_iter < nb_max) and (norme > seuil)):
            w = self.__w.copy()
            self.train_step(desc_set, label_set, stabilised)
            norme = np.sum(np.abs(w - self.__w))
            nb_iter += 1
            liste_diff.append(norme)

        if verbose:
            print(f"train {self} : {nb_iter} appels à train_step")

        return liste_diff
    
    def score(self, x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        y = self.__augmente(x)
        return self.__w@y
    
    def predict(self, x):
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        if self.score(x) < 0:
            return -1
        else:
            return 1


class ClassifierPerceptronStable(ClassifierPerceptron):
    """ Perceptron de Rosenblatt stabilisé
    """
    def __init__(self, input_dimension, learning_rate=0.01, init=True,verbose=False):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (>0)
                - learning_rate (par défaut 0.01): epsilon
                - init est le mode d'initialisation de w:
                    - si True (par défaut): initialisation à 0 de w,
                    - si False : initialisation par tirage aléatoire de valeurs petites
                - verbose: pour dire si on veut afficher la valeur d'initialisation
        """
        super().__init__(input_dimension, learning_rate, init,verbose)  # Appel du constructeur de la classe mère
        if verbose:
            print(f"{super().__str__()} (stabilise)")

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__() + "Stabilisé"

    
    def train(self, desc_set, label_set, nb_max=100, seuil=0.001,stabilised=True, verbose=False):
        """ Apprentissage itératif du perceptron sur le dataset donné.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
                - nb_max (par défaut: 100) : nombre d'itérations maximale
                - seuil (par défaut: 0.01) : seuil de convergence
                - verbose (par défaut: False): affichage de messages d'information
            Retour: la fonction rend une liste
                - liste des valeurs de norme de différences
        """
        return super().train(desc_set, label_set, nb_max, seuil, stabilised, verbose)


class ClassifierMultiOAA(Classifier):
    """ Classifieur multi-classes
    """
    def __init__(self, cl_bin):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (espace originel)
                - cl_bin: classifieur binaire positif/négatif
            Hypothèse : input_dimension > 0
        """
        super().__init__(cl_bin.get_dimension())
        self.__cl_bin = cl_bin
        self.__liste_cl = []
        
        
    def train(self, desc_set, label_set):
        """ Permet d'entrainer le modele sur l'ensemble donné
            réalise une itération sur l'ensemble des données prises aléatoirement
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """    
        nCl = len(np.unique(label_set))
        for _ in range(nCl):
            self.__liste_cl.append(copy.deepcopy(self.__cl_bin))

        for i in range(nCl):
            ytmp = np.where(label_set == i, 1, -1)
            cl_bin_curr = self.__liste_cl[i]
            cl_bin_curr.train(desc_set, ytmp)
        
    
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        return np.array([cl_bin.score(x) for cl_bin in self.__liste_cl])
        
    def predict(self, x):
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        return np.argmax(self.score(x))

#------------------------------------------------------------------------------------------------------------------TME 7

import graphviz as gv


def classe_majoritaire(Y):
    """ Y : (array) : array de labels
        rend la classe majoritaire ()
    """
    counts_labels = np.unique(Y, return_counts=True)
    indice_classe_maj = np.argmax(counts_labels[1])
    return counts_labels[0][indice_classe_maj]


def shannon(P, k=0):
    """ list[Number] -> float
        Hypothèse: P est une distribution de probabilités
        - P: distribution de probabilités
        rend la valeur de l'entropie de Shannon correspondante
    """
    if k == 0:
        k = len(P)
    if k == 1 or k == 0:
        return 0
    
    entropie = np.sum(np.array([-p*(np.log(p)/np.log(k)) for p in P if p != 0]))
    
    if entropie < -0.1 or entropie > 1.1:   #normalement 0 et 1 mais pour éviter les approximations à 1.0000002
        print(f"Entropie = {entropie}")
        raise ValueError("On n'est pas entre 0 et 1 !")
    return entropie


def entropie(Y, k = 0):
    """ Y : (array) : ensemble de labels de classe
        rend l'entropie de l'ensemble Y
    """
    distribution = np.unique(Y, return_counts=True)[1]
    total = np.sum(distribution)
    distribution_proba = [x/total for x in distribution]
    
    return shannon(distribution_proba, k)


class NoeudCategoriel:
    """ Classe pour représenter des noeuds d'un arbre de décision
    """
    def __init__(self, num_att=-1, nom=''):
        """ Constructeur: il prend en argument
            - num_att (int) : le numéro de l'attribut auquel il se rapporte: de 0 à ...
              si le noeud se rapporte à la classe, le numéro est -1, on n'a pas besoin
              de le préciser
            - nom (str) : une chaîne de caractères donnant le nom de l'attribut si
              il est connu (sinon, on ne met rien et le nom sera donné de façon 
              générique: "att_Numéro")
        """
        self.__attribut = num_att    # numéro de l'attribut
        if (nom == ''):            # son nom si connu
            self.__nom_attribut = 'att_'+str(num_att)
        else:
            self.__nom_attribut = nom 
        self.__Les_fils = None       # aucun fils à la création, ils seront ajoutés
        self.__classe   = None       # valeur de la classe si c'est une feuille
        
    def est_feuille(self):
        """ rend True si l'arbre est une feuille 
            c'est une feuille s'il n'a aucun fils
        """
        return self.__Les_fils == None
    
    def ajoute_fils(self, valeur, Fils):
        """ valeur : valeur de l'attribut de ce noeud qui doit être associée à Fils
                     le type de cette valeur dépend de la base
            Fils (NoeudCategoriel) : un nouveau fils pour ce noeud
            Les fils sont stockés sous la forme d'un dictionnaire:
            Dictionnaire {valeur_attribut : NoeudCategoriel}
        """
        if self.__Les_fils == None:
            self.__Les_fils = dict()
        self.__Les_fils[valeur] = Fils
        # Rem: attention, on ne fait aucun contrôle, la nouvelle association peut
        # écraser une association existante.
    
    def ajoute_feuille(self,classe):
        """ classe: valeur de la classe
            Ce noeud devient un noeud feuille
        """
        self.__classe    = classe
        self.__Les_fils  = None   # normalement, pas obligatoire ici, c'est pour être sûr
        
    def classifie(self, exemple):
        """ exemple : numpy.array
            rend la classe de l'exemple 
            on rend la valeur None si l'exemple ne peut pas être classé (cf. les questions
            posées en fin de ce notebook)
        """
        if self.est_feuille():
            return self.__classe
        if exemple[self.__attribut] in self.__Les_fils:
            # descente récursive dans le noeud associé à la valeur de l'attribut
            # pour cet exemple:
            return self.__Les_fils[exemple[self.__attribut]].classifie(exemple)
        else:
            # Cas particulier : on ne trouve pas la valeur de l'exemple dans la liste des
            # fils du noeud... Voir la fin de ce notebook pour essayer de résoudre ce mystère...
            print('\t*** Warning: attribut ',self.__nom_attribut,' -> Valeur inconnue: ',exemple[self.__attribut])
            return None
    
    def compte_feuilles(self):
        """ rend le nombre de feuilles sous ce noeud
        """
        if self.est_feuille():
            return 1
        total = 0
        for noeud in self.__Les_fils:
            total += self.__Les_fils[noeud].compte_feuilles()
        return total
     
    def to_graph(self, g, prefixe='A'):
        """ construit une représentation de l'arbre pour pouvoir l'afficher graphiquement
            Cette fonction ne nous intéressera pas plus que ça, elle ne sera donc pas expliquée            
        """
        if self.est_feuille():
            g.node(prefixe,str(self.__classe),shape='box')
        else:
            g.node(prefixe, self.__nom_attribut)
            i =0
            for (valeur, sous_arbre) in self.__Les_fils.items():
                sous_arbre.to_graph(g,prefixe+str(i))
                g.edge(prefixe,prefixe+str(i), str(valeur))
                i = i+1        
        return g


def construit_AD(X,Y,epsilon,LNoms = [], verbose=False):
    """ X,Y : dataset
        epsilon : seuil d'entropie pour le critère d'arrêt 
        LNoms : liste des noms de features (colonnes) de description 
    """

    entropie_ens = entropie(Y)
    if verbose:
        print(f"Construction: entropie classe {entropie_ens:1.5f}")
    if (entropie_ens <= epsilon):
        # ARRET : on crée une feuille
        noeud = NoeudCategoriel(-1,"Label")
        noeud.ajoute_feuille(classe_majoritaire(Y))
        if verbose:
            print("\tajout d'une feuille avec la classe {classe_majoritaire(Y)}")
    else:
        gain_max = 0.0
        i_best = -1
        Xbest_valeurs = None
        
        #############
        
        for i in range(len(X[0])):
            valeurs = np.array(np.unique(X[:, i], return_counts=True)).T
            ent_att = np.sum([entropie(Y[X[:, i]==val])*count/len(X[:, i]) for val, count in valeurs])
            gain = entropie_ens - ent_att
            if gain_max < gain:
                gain_max = gain
                Xbest_valeurs = valeurs[:, 0]
                i_best = i
            

        if verbose:
            nom = str(i_best)
            if LNoms != []:
                nom = LNoms[i_best]
            print(f"\tMeilleur: {nom}: gain= {gain_max:1.5f}")
        if (i_best != -1):
            if len(LNoms)>0:  # si on a des noms de features
                noeud = NoeudCategoriel(i_best,LNoms[i_best])    
            else:
                noeud = NoeudCategoriel(i_best)
            for v in Xbest_valeurs:
                if verbose:
                    print(f"\tdescente pour {v}")
                noeud.ajoute_fils(v,construit_AD(X[X[:,i_best]==v], Y[X[:,i_best]==v],epsilon,LNoms,verbose))
        else:
            noeud = NoeudCategoriel(-1,"Label")
            noeud.ajoute_feuille(classe_majoritaire(Y))
    return noeud


class ClassifierArbreDecision(Classifier):
    """ Classe pour représenter un classifieur par arbre de décision
    """
    
    def __init__(self, input_dimension, epsilon, LNoms=[]):
        """ Constructeur
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
                - epsilon (float) : paramètre de l'algorithme (cf. explications précédentes)
                - LNoms : Liste des noms de dimensions (si connues)
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__epsilon = epsilon
        self.__LNoms = LNoms
        # l'arbre est manipulé par sa racine qui sera un Noeud
        self.__racine = None
        
    def __str__(self):
        """  -> str
            rend une chaîne de caractères (méthode toString) avec le nom du classifieur avec ses paramètres
        """
        return  super().__str__()+' - ArbreDecision ['+str(super().get_dimension()) + '] eps='+str(self.__epsilon)
        
    def train(self, desc_set, label_set,verbose=False):
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        self.__racine = construit_AD(desc_set, label_set, self.__epsilon, self.__LNoms, verbose) 

    
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        # cette méthode ne fait rien dans notre implémentation :
        pass
    
    def predict(self, x):
        """ x (array): une description d'exemple
            rend la prediction sur x             
        """
        return self.__racine.classifie(x)



    def accuracy(self, desc_set, label_set):
        """ Permet de calculer la qualité du système sur un dataset donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """
        prediction = []
        for i in range(len(label_set)):
            prediction.append(self.predict(desc_set[i]))
        # comparer avec label 
        verif = np.where(prediction == label_set, 1, 0)
        return np.sum(verif)/len(prediction)


    
    def number_leaves(self):
        """ rend le nombre de feuilles de l'arbre
        """
        return self.__racine.compte_feuilles()
    
    def draw(self,GTree):
        """ affichage de l'arbre sous forme graphique
            Cette fonction modifie GTree par effet de bord
        """
        self.__racine.to_graph(GTree)


def discretise(m_desc, m_class, num_col,verbose=False):
    """ input:
            - m_desc : (np.array) matrice des descriptions toutes numériques
            - m_class : (np.array) matrice des classes (correspondant à m_desc)
            - num_col : (int) numéro de colonne de m_desc à considérer
            - nb_classes : (int) nombre initial de labels dans le dataset (défaut: 2)
            verbose: pour afficher des messages de débuggage
        output: tuple : ((seuil_trouve, entropie), (liste_coupures,liste_entropies))
            -> seuil_trouve (float): meilleur seuil trouvé
            -> entropie (float): entropie du seuil trouvé (celle qui minimise)
            -> liste_coupures (List[float]): la liste des valeurs seuils qui ont été regardées
            -> liste_entropies (List[float]): la liste des entropies correspondantes aux seuils regardés
            (les 2 listes correspondent et sont donc de même taille)
            REMARQUE: dans le cas où il y a moins de 2 valeurs d'attribut dans m_desc, aucune discrétisation
            n'est possible, on rend donc ((None , +Inf), ([],[])) dans ce cas            
    """
    # Liste triée des valeurs différentes présentes dans m_desc:
    l_valeurs = np.unique(m_desc[:,num_col])
    
    # Si on a moins de 2 valeurs, pas la peine de discrétiser:
    if (len(l_valeurs) < 2):
        return ((None, float('Inf')), ([],[]))
    
    # Initialisation
    best_seuil = None
    best_entropie = float('Inf')
    
    # pour voir ce qui se passe, on va sauver les entropies trouvées et les points de coupures:
    liste_entropies = []
    liste_coupures = []
    
    nb_exemples = len(m_class)
    
    for v in l_valeurs:
        cl_inf = m_class[m_desc[:,num_col]<=v]
        cl_sup = m_class[m_desc[:,num_col]>v]
        nb_inf = len(cl_inf)
        nb_sup = len(cl_sup)
        
        # calcul de l'entropie de la coupure
        val_entropie_inf = entropie(cl_inf) # entropie de l'ensemble des inf
        val_entropie_sup = entropie(cl_sup) # entropie de l'ensemble des sup
        
        val_entropie = (nb_inf / float(nb_exemples)) * val_entropie_inf \
                       + (nb_sup / float(nb_exemples)) * val_entropie_sup
        
        # Ajout de la valeur trouvée pour retourner l'ensemble des entropies trouvées:
        liste_coupures.append(v)
        liste_entropies.append(val_entropie)
        if verbose:
            print(f"Discretise: coupure en {v} -> entropie de {val_entropie:1.4f}")
            
        # si cette coupure minimise l'entropie, on mémorise ce seuil et son entropie:
        if (best_entropie > val_entropie):
            best_entropie = val_entropie
            best_seuil = v
    if verbose:
        print(f"Discretise: *** meilleure coupure en {best_seuil} avec une entropie de {best_entropie:1.4f} ***")
    return (best_seuil, best_entropie), (liste_coupures,liste_entropies)


def partitionne(m_desc,m_class,n,s):
    """ input:
            - m_desc : (np.array) matrice des descriptions toutes numériques
            - m_class : (np.array) matrice des classes (correspondant à m_desc)
            - n : (int) numéro de colonne de m_desc
            - s : (float) seuil pour le critère d'arrêt
        Hypothèse: m_desc peut être partitionné ! (il contient au moins 2 valeurs différentes)
        output: un tuple composé de 2 tuples
    """
    return ((m_desc[m_desc[:,n]<=s], m_class[m_desc[:,n]<=s]), \
            (m_desc[m_desc[:,n]>s], m_class[m_desc[:,n]>s]))


class NoeudNumerique:
    """ Classe pour représenter des noeuds numériques d'un arbre de décision
    """
    def __init__(self, num_att=-1, nom=''):
        """ Constructeur: il prend en argument
            - num_att (int) : le numéro de l'attribut auquel il se rapporte: de 0 à ...
              si le noeud se rapporte à la classe, le numéro est -1, on n'a pas besoin
              de le préciser
            - nom (str) : une chaîne de caractères donnant le nom de l'attribut si
              il est connu (sinon, on ne met rien et le nom sera donné de façon 
              générique: "att_Numéro")
        """
        self.__attribut = num_att    # numéro de l'attribut
        if (nom == ''):            # son nom si connu
            self.__nom_attribut = 'att_'+str(num_att)
        else:
            self.__nom_attribut = nom 
        self.__seuil = None          # seuil de coupure pour ce noeud
        self.__Les_fils = None       # aucun fils à la création, ils seront ajoutés
        self.__classe   = None       # valeur de la classe si c'est une feuille
        
    def est_feuille(self):
        """ rend True si l'arbre est une feuille 
            c'est une feuille s'il n'a aucun fils
        """
        return self.__Les_fils == None
    
    def ajoute_fils(self, val_seuil, fils_inf, fils_sup):
        """ val_seuil : valeur du seuil de coupure
            fils_inf : fils à atteindre pour les valeurs inférieures ou égales à seuil
            fils_sup : fils à atteindre pour les valeurs supérieures à seuil
        """
        if self.__Les_fils == None:
            self.__Les_fils = dict()            
        self.__seuil = val_seuil
        self.__Les_fils['inf'] = fils_inf
        self.__Les_fils['sup'] = fils_sup        
    
    def ajoute_feuille(self,classe):
        """ classe: valeur de la classe
            Ce noeud devient un noeud feuille
        """
        self.__classe    = classe
        self.__Les_fils  = None   # normalement, pas obligatoire ici, c'est pour être sûr
        
    def classifie(self, exemple):
        """ exemple : numpy.array
            rend la classe de l'exemple (pour nous, soit +1, soit -1 en général)
            on rend la valeur 0 si l'exemple ne peut pas être classé (cf. les questions
            posées en fin de ce notebook)
        """
        if self.est_feuille():
            return self.__classe
        
        elif exemple[self.__attribut] <= self.__seuil:
            return self.__Les_fils['inf'].classifie(exemple)

        elif exemple[self.__attribut] > self.__seuil:
            return self.__Les_fils['sup'].classifie(exemple)

        else:
            return 0

    
    def compte_feuilles(self):
        """ rend le nombre de feuilles sous ce noeud
        """
        if self.est_feuille():
            return 1
        
        compte = self.__Les_fils['inf'].compte_feuilles() + self.__Les_fils['sup'].compte_feuilles()

        return compte
     
    def to_graph(self, g, prefixe='A'):
        """ construit une représentation de l'arbre pour pouvoir l'afficher graphiquement
            Cette fonction ne nous intéressera pas plus que ça, elle ne sera donc 
            pas expliquée            
        """
        if self.est_feuille():
            g.node(prefixe,str(self.__classe),shape='box')
        else:
            g.node(prefixe, str(self.__nom_attribut))
            self.__Les_fils['inf'].to_graph(g,prefixe+"g")
            self.__Les_fils['sup'].to_graph(g,prefixe+"d")
            g.edge(prefixe,prefixe+"g", '<='+ str(self.__seuil))
            g.edge(prefixe,prefixe+"d", '>'+ str(self.__seuil))                
        return g


def construit_AD_num(X,Y,epsilon,LNoms = [], verbose=False):
    """ X,Y : dataset
        epsilon : seuil d'entropie pour le critère d'arrêt 
        LNoms : liste des noms de features (colonnes) de description 
        verbose: pour afficher des messages de débuggage
    """
    
    # dimensions de X:
    (nb_lig, nb_col) = X.shape
    
    entropie_classe = entropie(Y)
    
    if (entropie_classe <= epsilon) or  (nb_lig <=1):
        # ARRET : on crée une feuille
        noeud = NoeudCategoriel(-1,"Label")  # On met la feuille dans un noeud catégoriel
        classe_choisie = classe_majoritaire(Y)
        noeud.ajoute_feuille(classe_choisie)
        if verbose:
            print("AD: construction d'une feuille avec {classe_choisie}")
    else:
        gain_max = 0.0  # meilleur gain trouvé (initalisé à 0.0 => aucun gain)
        i_best = -1     # numéro du meilleur attribut (init à -1 (aucun))
        
        #############
        
        for i in range(nb_col):
            best, listes = discretise(X, Y, i)
            seuil, ent = best
            gain = entropie_classe - ent
            if gain > gain_max:
                gain_max = gain
                i_best = i
                Xbest_tuple = partitionne(X, Y, i, seuil)
                Xbest_seuil = seuil
                


        # COMPLETER CETTE PARTIE : ELLE DOIT PERMETTRE D'OBTENIR DANS
        # i_best : le numéro de l'attribut qui maximise le gain d'information.  En cas d'égalité,
        #          le premier rencontré est choisi.
        # gain_max : la plus grande valeur de gain d'information trouvée.
        # Xbest_tuple : le tuple rendu par partionne() pour le meilleur attribut trouvé
        # Xbest_seuil : le seuil de partitionnement associé au meilleur attribut
        #
        # Remarque : attention, la fonction discretise() peut renvoyer un tuple contenant
        # None (pas de partitionnement possible)n dans ce cas, on considèrera que le
        # résultat d'un partitionnement est alors ((X,Y),(None,None))
        
        ############
        if (i_best != -1): # Un attribut qui amène un gain d'information >0 a été trouvé
            if len(LNoms)>0:  # si on a des noms de features
                noeud = NoeudNumerique(i_best,LNoms[i_best]) 
            else:
                noeud = NoeudNumerique(i_best)
            ((left_data,left_class), (right_data,right_class)) = Xbest_tuple
            noeud.ajoute_fils( Xbest_seuil, \
                              construit_AD_num(left_data,left_class, epsilon, LNoms), \
                              construit_AD_num(right_data,right_class, epsilon, LNoms) )
        else: # aucun attribut n'a pu améliorer le gain d'information
              # ARRET : on crée une feuille
            noeud = NoeudNumerique(-1,"Label")
            noeud.ajoute_feuille(classe_majoritaire(Y))
        
    return noeud


class ClassifierArbreNumerique(Classifier):
    """ Classe pour représenter un classifieur par arbre de décision numérique
    """
    
    def __init__(self, input_dimension, epsilon, LNoms=[]):
        """ Constructeur
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
                - epsilon (float) : paramètre de l'algorithme (cf. explications précédentes)
                - LNoms : Liste des noms de dimensions (si connues)
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__epsilon = epsilon
        self.__LNoms = LNoms
        # l'arbre est manipulé par sa racine qui sera un Noeud
        self.__racine = None
        
    def __str__(self):
        """  -> str
            rend le nom du classifieur avec ses paramètres
        """
        return  super().__str__()+' - ArbreNumerique ['+str(super().get_dimension()) + '] eps='+str(self.__epsilon)
        
    def train(self, desc_set, label_set,verbose=False):
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            verbose: pour afficher des messages de débuggage
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        self.__racine = construit_AD_num(desc_set, label_set, self.__epsilon, self.__LNoms, verbose)
   
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        # cette méthode ne fait rien dans notre implémentation :
        pass
    
    def predict(self, x):
        """ x (array): une description d'exemple
            rend la prediction sur x             
        """
        return self.__racine.classifie(x)

    def accuracy(self, desc_set, label_set):  # Version propre à aux arbres
        """ Permet de calculer la qualité du système sur un dataset donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """
        #prediction = np.apply_along_axis(self.predict, 1, desc_set) 
        # -> cela me rend des versic au lieu de versicolor et des virgin au lieu de virginica et je n'ai pas réussi à le changer

        prediction = []
        for i in range(len(label_set)):
            prediction.append(self.predict(desc_set[i]))
        # comparer avec label 
        verif = np.where(prediction == label_set, 1, 0)
        return np.sum(verif)/len(prediction)
        

    def number_leaves(self):
        """ rend le nombre de feuilles de l'arbre
        """
        return self.__racine.compte_feuilles()
    
    def affiche(self,GTree):
        """ affichage de l'arbre sous forme graphique
            Cette fonction modifie GTree par effet de bord
        """
        self.__racine.to_graph(GTree)


def construit_AD_gen(X,Y,epsilon, LNoms, LTypes,verbose=False):
    """ X,Y : dataset
        epsilon : seuil d'entropie pour le critère d'arrêt 
        LNoms : liste des noms de features (colonnes) de description 
        LTypes: liste de booléens qui donne le type des features :
                LTypes[i] est True si LNoms[i] est un attribut numérique
                LTypes[i] est False si LNoms[i] est un attribut symbolique
        verbose: pour afficher des messages de débuggage
        Hypothèse: len(LTypes) >0 et len(LNoms]>0
    """
    
    # dimensions de X:
    (nb_lig, nb_col) = X.shape
    entropie_classe = entropie(Y)
    
    if (entropie_classe <= epsilon) or  (nb_lig <=1):
        # ARRET : on crée une feuille
        noeud = NoeudNumerique(-1,"Label")
        if len(Y) <1:
            noeud.ajoute_feuille(None)    
        else:
            noeud.ajoute_feuille(classe_majoritaire(Y))
    else:
        LCols_num = [i for i in range(0,len(LTypes)) if LTypes[i]]
        if len(LCols_num) == 0: # Pas d'attributs numériques
            return construit_AD(X,Y,epsilon,LNoms)
            
        LCols_cat = [i for i in range(0,len(LTypes)) if not(LTypes[i])]
        if len(LCols_cat) == 0: # Pas d'attributs catégoriels
            return construit_AD_num(X, Y, epsilon, LNoms)

        gain_max = 0.0  # meilleur gain trouvé (initalisé à 0.0 => aucun gain)
        i_best = -1     # numéro du meilleur attribut (init à -1 (aucun))        
        #############
        for i in range(0,X.shape[1]):
            if LTypes[i]:  # attribut numérique
                best, listes = discretise(X, Y, i)
                seuil, ent = best
                gain = entropie_classe - ent
                if gain > gain_max:
                    gain_max = gain
                    i_best = i
                    Xbest_tuple = partitionne(X, Y, i, seuil)
                    Xbest_seuil = seuil

            else: # attribut catégoriel
                valeurs = np.array(np.unique(X[:, i], return_counts=True)).T
                ent_att = np.sum([entropie(Y[X[:, i]==val])*count/len(X[:, i]) for val, count in valeurs])
                gain = entropie_classe - ent_att
                if gain > gain_max:
                    gain_max = gain
                    #print(f"coucou valeurs = {valeurs}")
                    Xbest_valeurs = valeurs[:, 0]
                    #print(f"coucou Xbest_valeurs = {Xbest_valeurs}")
                    i_best = i

            if verbose:
                nom = str(i)
                if LNoms != []:
                    nom = LNoms[i]
                print(f"\tattribut {nom}: gain= {gain:1.5f} et entropie_classe = {entropie_classe: 1.5f}")
        ############
        if verbose:
            nom = str(i_best)
            if LNoms != []:
                nom = LNoms[i_best]
            print(f"l'attribut choisi est : attribut {nom}")
       
        if (i_best != -1): # Un attribut qui amène un gain d'information >0 a été trouvé
            if LTypes[i_best]:
                if len(LNoms)>0:  # si on a des noms de features
                    noeud = NoeudNumerique(i_best,LNoms[i_best]) 
                else:
                    noeud = NoeudNumerique(i_best)
                ((left_data,left_class), (right_data,right_class)) = Xbest_tuple
                noeud.ajoute_fils( Xbest_seuil, \
                                construit_AD_gen(left_data,left_class, epsilon, LNoms, LTypes, verbose), \
                                construit_AD_gen(right_data,right_class, epsilon, LNoms, LTypes, verbose) )
            else:
                if len(LNoms)>0:  # si on a des noms de features
                    noeud = NoeudCategoriel(i_best,LNoms[i_best])    
                else:
                    noeud = NoeudCategoriel(i_best)
                for v in Xbest_valeurs:
                    noeud.ajoute_fils(v, construit_AD_gen(X[X[:,i_best]==v], Y[X[:,i_best]==v],epsilon,LNoms, LTypes, verbose))

        ###########################################################        
        else: # aucun attribut n'a pu améliorer le gain d'information
              # ARRET : on crée une feuille
            noeud = NoeudCategoriel(-1,"Label")
            noeud.ajoute_feuille(classe_majoritaire(Y))
        
    return noeud


class ClassifierArbreGeneral(Classifier):
    """ Classe pour représenter un classifieur par arbre de décision (numérique ou catégoriel)
    """
    
    def __init__(self, input_dimension, epsilon, LNoms=[], LTypes=[]):
        """ Constructeur
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
                - epsilon (float) : paramètre de l'algorithme (cf. explications précédentes)
                - LNoms : Liste des noms de dimensions (si connues)
            LTypes: liste de booléens qui donne le type des features :
                LTypes[i] est True si LNoms[i] est un attribut numérique
                LTypes[i] est False si LNoms[i] est un attribut symbolique
                si la liste est vide, on considère que tous les attributs 
                sont numériques (comme si la liste ne contenait que des True)
            Hypothèses : 
                - input_dimension > 0
                - si len(LTypes) vaut soit 0 (vide), soit input_dimension
                - si len(Noms) vaut soit 0 (vide), soit input_dimension
            
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        #self.__dimension = input_dimension
        self.__epsilon = epsilon
        
        if len(LNoms) == 0:
            self.__LNoms = ['att_'+str(i) for i in range(0,input_dimension)]
        else:
            self.__LNoms = LNoms
            
        if len(LTypes) == 0:
            self.__LTypes = [1]*input_dimension
        else:
            self.__LTypes = LTypes        
        self.__racine = None
        
    def __str__(self):
        """  -> str
            rend le nom du classifieur avec ses paramètres
        """
        return  super().__str__()+' - ArbreGeneral ['+str(super().get_dimension()) + '] eps='+str(self.__epsilon)
        
    def train(self, desc_set, label_set,verbose=False):
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            verbose: pour afficher des messages de débuggage
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        self.__racine = construit_AD_gen(desc_set, label_set, self.__epsilon, self.__LNoms, \
            self.__LTypes, verbose)
   
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        # cette méthode ne fait rien dans notre implémentation :
        pass
    
    def predict(self, x):
        """ x (array): une description d'exemple
            rend la prediction sur x             
        """
        return self.__racine.classifie(x)

    def accuracy(self, desc_set, label_set):  # Version propre à aux arbres
        """ Permet de calculer la qualité du système sur un dataset donné
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """

        prediction = []
        for i in range(len(label_set)):
            prediction.append(self.predict(desc_set[i]))
        # comparer avec label 
        verif = np.where(prediction == label_set, 1, 0)
        return np.sum(verif)/len(prediction)

    def number_leaves(self):
        """ rend le nombre de feuilles de l'arbre
        """
        return self.__racine.compte_feuilles()
    
    def affiche(self,GTree):
        """ affichage de l'arbre sous forme graphique
            Cette fonction modifie GTree par effet de bord
        """
        self.__racine.to_graph(GTree)
# ---------------------------












































































































































