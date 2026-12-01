# -*- coding: utf-8 -*-

"""
Package: iads
File: Clustering.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""

# ---------------------------
# Fonctions de Clustering

# import externe
import numpy as np
import pandas as pd
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import math

# ------------------------ 

from abc import ABC, abstractmethod
import scipy.cluster.hierarchy


class Distance(ABC):
    """ Classe abstraite pour représenter des mesures de distances
        Elle permet de définir une hiérarchie pour les distances
    """
    def __init__(self,nom):
        """ Constructeur:
            prend en argument le nom (str) de la distance créé
        """
        self.__nom:str = nom
        
    @abstractmethod
    def calcule(self, v, M):
        """ Arguments:
                - v: un vecteur 
                - M: un vecteur ou une matrice 
            Hypothèse: v et M ont le même nombre de colonnes
            Retour:
                - un float si M est une vecteur: distance entre v et M
                - une np.series si M est une matrice: distances entre le vecteur v et chaque vecteur de M
        """
        # le calcul de distance dépend de la mesure que l'on utilise, il sera implémenté
        # dans les sous-classes de cette classe.
        pass
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return "Distance "+self.__nom


class DistanceEuclidienne(Distance):
    """ Classe représentant la distance euclidienne
    """
    def __init__(self):
        """ Constructeur
        """
        super().__init__("euclidienne")
        
    def calcule(self, v, M):
        """ Arguments:
                - v: un vecteur 
                - M: un vecteur ou une matrice
            Hypothèse: v et M ont le même nombre de colonnes
            Retour:
                - un float si M est une vecteur: distance entre v et M
                - une np.series si M est une matrice: distances entre le vecteur v et chaque vecteur de M
        """
        if v.ndim != 1:
            raise TypeError("Argument incorrect: le premier argument doit être un vecteur")
        if M.ndim == 1:
            return np.linalg.norm(M-v)
        diff = M - v
        return np.sqrt(np.sum(diff*diff, axis = 1))


        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__()


class DistanceMinkowski(Distance):

    def __init__(self, p = 2):
        super().__init__(f"Minkowski p = {p}")
        self.__p = p

    def calcule(self, v, M):
        """
        entrées : -v un vecteur (obligatoirement)
                  -M une matrice ou un vecteur
        retour : un float ou un np.array de float
        """
        if v.ndim != 1:
            raise TypeError("Argument incorrect: le premier argument doit être un vecteur")
        if M.ndim == 1:
            return np.linalg.norm(v - M, ord = self.__p)   #ord permet d'avoir la norme de Minkowski
        else:
            return np.linalg.norm(v - M, ord = self.__p, axis = 1)     #axis = 1 nous rend un vecteur dont chaque valeur est la norme de (v moins une ligne de M)

    def __str__(self):
        return super().__str__()


class Linkage(ABC):
    """ Classe abstraite pour représenter des approches Linkage
    """
    def __init__(self,nom):
        """ Constructeur:
            prend en argument:
                - nom (str) du linkage
        """
        self.__nom: str = nom
        
    @abstractmethod
    def calcule(self, G1, G2, verbose= False):
        """ Arguments:
                - G1 et G2 sont des dataframes ou des np.array
                - verbose: pour afficher des messages de débuggage si besoin
            Hypothèse: 
                - G1 et G2 ont le même nombre de colonnes
            Retour:
                - la distance entre G1 et G2 selon le linkage
        """
        pass
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return "Linkage "+self.__nom


class LinkageComplete(Linkage):
    """ Classe pour le linkage "Complete"
    """
    def __init__(self,distance=DistanceEuclidienne()):
        """ Constructeur:
            prend en argument:
                - nom (str) du linkage
                - distance (Distance): mesure de distance entre 2 exemples
                  par défaut: distance euclidienne
        """
        super().__init__("complete")
        self.__distance = distance
        
    def calcule(self, G1, G2,verbose=False):
        """ Arguments:
                - G1 et G2 sont des dataframes ou des np.array
                - verbose: pour afficher des messages de débuggage si besoin
            Hypothèse: 
                - G1 et G2 ont le même nombre de colonnes
            Retour:
                - la distance entre G1 et G2 selon le linkage
        """
        G1 = np.array(G1)
        G2 = np.array(G2)
        if G1.ndim == 1:
            return np.max(self.__distance.calcule(G1, G2))
        maxima = [np.max(self.__distance.calcule(x, G2)) for x in G1]
        #maxima = np.apply_along_axis(self.__distance.calcule, 1, G1, G2) -> étonnamment cette version est plus lente que celle en haut
        return np.max(maxima)

        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__()+ " ("+self.__distance.__str__()+")"


class LinkageSimple(Linkage):
    """ Classe pour le linkage "Simple"
    """
    def __init__(self,distance=DistanceEuclidienne()):
        """ Constructeur:
            prend en argument:
                - nom (str) du linkage
                - distance (Distance): mesure de distance entre 2 exemples
                  par défaut: distance euclidienne
        """
        super().__init__("simple")
        self.__distance = distance
        
    def calcule(self, G1, G2,verbose=False):
        """ Arguments:
                - G1 et G2 sont des dataframes ou des np.array
                - verbose: pour afficher des messages de débuggage si besoin
            Hypothèse: 
                - G1 et G2 ont le même nombre de colonnes
            Retour:
                - la distance entre G1 et G2 selon le linkage
        """
        G1 = np.array(G1)
        G2 = np.array(G2)
        if G1.ndim == 1:
            return np.min(self.__distance.calcule(G1, G2))
        minima = np.apply_along_axis(self.__distance.calcule, 1, G1, G2)
        #minima = [np.min(self.__distance.calcule(x, G2)) for x in G1]
        return np.min(minima)
        
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__()+ " ("+self.__distance.__str__()+")"


class LinkageAverage(Linkage):
    """ Classe pour le linkage "Average"
    """
    def __init__(self,distance=DistanceEuclidienne()):
        """ Constructeur:
            prend en argument:
                - nom (str) du linkage
                - distance (Distance): mesure de distance entre 2 exemples
                  par défaut: distance euclidienne
        """
        super().__init__("average")     
        self.__distance = distance

    def calcule(self, G1, G2,verbose=False):
        """ Arguments:
                - G1 et G2 sont des dataframes ou des np.array
                - verbose: pour afficher des messages de débuggage si besoin
            Hypothèse: 
                - G1 et G2 ont le même nombre de colonnes
            Retour:
                - la distance entre G1 et G2 selon le linkage
        """
        G1 = np.array(G1)
        G2 = np.array(G2)
        if G1.ndim == 1:
            return np.mean(self.__distance.calcule(G1, G2))
        moyennes = [np.mean(self.__distance.calcule(x, G2)) for x in G1]
        return np.mean(moyennes)
        
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__()+ " ("+self.__distance.__str__()+")"


class LinkageCentroide(Linkage):
    """ Classe pour le linkage "Centroide"
    """
    def __init__(self,distance=DistanceEuclidienne()):
        """ Constructeur:
            prend en argument:
                - nom (str) du linkage
                - distance (Distance): mesure de distance entre 2 exemples
                  par défaut: distance euclidienne
        """
        super().__init__("centroide")
        self.__distance = distance

    def calcule(self, G1, G2,verbose=False):
        """ Arguments:
                - G1 et G2 sont des dataframes ou des np.array
                - verbose: pour afficher des messages de débuggage si besoin
            Hypothèse: 
                - G1 et G2 ont le même nombre de colonnes
            Retour:
                - la distance entre G1 et G2 selon le linkage
        """
        G1 = np.array(G1)
        G2 = np.array(G2)
        if G1.ndim == 1:
            c1 = G1
        else:
            c1 = np.mean(G1, axis = 0)
        if G2.ndim == 1:
            c2 = G2
        else:
            c2 = np.mean(G2, axis = 0)
        
        return np.linalg.norm(c1 - c2)
        
        
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        return super().__str__()+ " ("+self.__distance.__str__()+")"


def CHA_initialise(df):
    return {i:[i] for i in range(len(df))}


def CHA_fusionne(df, p0, Linkage, verbose = False):
    matrice = np.array(df)
    min = math.inf
    cles_restantes = list(p0.keys())
    for x in p0:
        cles_restantes.remove(x)
        for y in cles_restantes:
            cur_val = Linkage.calcule(matrice[p0[x]], matrice[p0[y]])
            if cur_val < min:
                min = cur_val
                cles = (x, y)
    
    p1 = {cle:p0[cle] for cle in p0 if cle != cles[0] and cle != cles[1]}
    new_cle = np.max(list(p0.keys())) + 1
    p1[new_cle] = p0[cles[0]] + p0[cles[1]]

    if verbose:
        print(f"CHA_fusionne: distance mininimale trouvée entre {cles} = {min}")
        print(f"CHA_fusionne: les 2 clusters dont les clés sont {cles} sont fusionnés")
        print(f"CHA_fusionne: on crée la  nouvelle clé {new_cle}  dans le dictionnaire.")
        print(f"CHA_fusionne: les clés de  {cles}  sont supprimées car leurs clusters ont été fusionnés.")

    return (p1, cles[0], cles[1], min)


def CHA_algorithme(df, Linkage, verbose = False):
    dic = CHA_initialise(df)
    liste_res = []
    for _ in range(len(df) - 1):
        dic_pro, x, y, z = CHA_fusionne(df, dic, Linkage, verbose)
        liste_res.append([x, y, z, len(dic[x])+len(dic[y])])
        dic = dic_pro

    return liste_res


def CHA_dendrogramme(liste_resultat, linkage):
        # Paramètre de la fenêtre d'affichage: 
    plt.figure(figsize=(30, 15)) # taille : largeur x hauteur
    plt.title(linkage.__str__(), fontsize=25)    
    plt.xlabel("Indice d'exemple", fontsize=25)
    plt.ylabel('Distance', fontsize=25)

    # Construction du dendrogramme pour notre clustering :
    scipy.cluster.hierarchy.dendrogram(
        liste_resultat, 
        leaf_font_size=24.,  # taille des caractères de l'axe des X
    )

    # Affichage du résultat obtenu:
    plt.show()


class KMoyennes():
    """ Classe implémentant l'algorithme des K-moyennes
    """
    def __init__(self, K, distance = DistanceEuclidienne() ):
        """ Argument:
                - K (int) : nombre de clusters voulus
                - distance (Distance): mesure de distance entre 2 exemples
                  par défaut: distance euclidienne
        """
        if K<1:
            raise TypeError("KMoyennes: K doit être strictement plus grand que 0 !")
        self.__K = K 
        self.__distance = distance

    def get_K(self):
        """ Accesseur de la variable __K
        """
        return self.__K

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        
        return f"KMoyennes (K={self.__K}, {self.__distance})"
 
    def inertie_cluster(self,Ens):
        """ Arguments :
                - Ens: array qui représente un cluster
            Hypothèse: len(Ens)> >= 2
            L'inertie est la somme (au carré) des distances des points au centroide.
        """
        c = np.mean(Ens, axis = 0)
        distances = self.__distance.calcule(c, Ens)
        return np.sum(distances*distances)
    
    def init(self,Ens):
        """ Argument :
                - Ens: Array contenant n exemples
        """
        ens = np.array(Ens)
        indices = np.random.choice(len(ens), size = self.__K, replace = False)
        return ens[indices]


    def plus_proche(self,exemple,Centres):
        """ Arguments :
                - exemple : Array contenant un exemple
                - Centres : Array contenant les K centres
        """
        ex = np.array(exemple)
        distances = self.__distance.calcule(ex, Centres)
        return np.argmin(distances)

    def affecte_cluster(self,Base,Centres):
        """ Arguments :
                - Base: Array contenant la base d'apprentissage
                - Centres : Array contenant des centroides
        """
        base = np.array(Base)
        dico = {i : [] for i in range(len(Centres))}
        for i in range(len(base)):
            cluster_choisi = self.plus_proche(base[i], Centres)
            dico[cluster_choisi].append(i)
    
        return dico

    def centroides(self,Base,U):
        """ Arguments :
                - Base : Array contenant la base d'apprentissage
                - U : Dictionnaire d'affectation
        """ 
        base = np.array(Base)
        return np.array([np.mean(base[U[i]], axis = 0) for i in U])
    

    def inertie_globale(self,Base, U):
        """ Arguments :
                - Base : Array pour la base d'apprentissage
                - U : Dictionnaire d'affectation
        """        
        base = np.array(Base)
        ingl = 0
        for i in U:
            ingl += self.inertie_cluster(base[U[i]])
        return ingl

    def train(self,Base, epsilon, iter_max, verbose=False):
        """ Arguments :
                - Base : Array pour la base d'apprentissage
                - epsilon : réel >0
                - iter_max : entier >1
                - verbose: pour afficher des messages de débuggage si besoin
        """        
        centres = self.init(Base)
        U = self.affecte_cluster(Base, centres)
        cpt = 1
        diff = self.inertie_globale(Base, U)
        inertie = diff
        if verbose:
            print(f"Etapes de l'apprentissage (epsilon = {epsilon} et iter_max = {iter_max}) :")
            print(f"Itération n°{cpt} : Inertie = {inertie : 1.4f}	Différence = --")
        while(cpt < iter_max and diff >= epsilon):
            centres = self.centroides(Base, U)
            U = self.affecte_cluster(Base, centres)
            new_inertie = self.inertie_globale(Base, U)
            diff = np.abs(inertie - new_inertie)
            inertie = new_inertie
            cpt += 1
            if verbose:
                print(f"Itération n°{cpt} : Inertie = {inertie : 1.4f}	Différence = {diff : 1.4f}")
        
        return centres, U
            
   
def affiche_resultat(Base,Centres,Affect):
    """ 
    Arguments :
            - ensemble d'exemples
            - ensemble de centroides
            - matrice d'affectation                
    """
    Base = np.array(Base)
    cCentres = np.array(Centres)
    couleurs = cm.tab20(np.linspace(0, 1, 20))[:len(Centres)]
    #dico_couleurs = {centre : couleurs[centre] for centre in Affect}
    centres_X = Centres[:, 0]
    centres_Y = Centres[:, 1]
    for (x, y) in zip(centres_X, centres_Y):
        plt.scatter(x, y, color = 'red', marker = 'x')

    for centre in Affect:
        for point in Affect[centre]:
            plt.scatter(Base[point, 0], Base[point, 1], color = couleurs[centre])

    plt.show()


def semin(centroides, distance = DistanceEuclidienne()):
    dist = np.apply_along_axis(distance.calcule, 1, centroides, centroides)
    dist = np.where(dist == 0, np.inf, dist)
    """
    for c in centroides:
        print(np.sum(centroides))
        print(f"sum(c) = {np.sum(c)}")
        les_autres = centroides[(centroides != c).all(axis = 1)] 
        print(les_autres)
        dist.append(np.min((distance.calcule(c, les_autres))))
    """
    return np.min(dist)


def index_Dunn(exemples, centroides, matrice_affectation, distance = DistanceEuclidienne()):
    sep = semin(centroides, distance)
    compacites = []

    for cluster in matrice_affectation:
        dist = []
        les_autres = matrice_affectation[cluster]
        for exemple in matrice_affectation[cluster]:
            les_autres.remove(exemple)
            if not len(les_autres):
                break
            dist.append(np.max((distance.calcule(exemples[exemple], exemples[les_autres]))))
        compacites.append(np.max(dist, initial = 0))
    return np.max(compacites)/sep


def index_XieBeni(exemples, centroides, matrice_affectation, distance = DistanceEuclidienne()):
    sep = semin(centroides, distance)
    compacites = []

    for c in matrice_affectation:
        compacites.append(np.sum((distance.calcule(centroides[c], exemples[matrice_affectation[c]])**2)))
    return np.sum(compacites)/sep































































