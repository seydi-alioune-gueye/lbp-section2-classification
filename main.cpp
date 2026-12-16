// Section 2 : places de parking libres (0) ou occupees (1)
// LBP + plus proche voisin avec la distance SAD.
// Usage : LBP.exe [dossier_des_images]     (par defaut : C:/CNRPark)

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

const int N = 100;  // images par classe, pour training et pour test

struct Exemple
{
    std::array<int, 256> lbp;
    int label;  // 0 = libre, 1 = occupe
};

// Meme calcul qu'a la section 1.
std::array<int, 256> calculerLBP(const cv::Mat& gris)
{
    const int dl[8] = { -1, -1, -1,  0,  1,  1,  1,  0 };
    const int dc[8] = { -1,  0,  1,  1,  1,  0, -1, -1 };
    std::array<int, 256> histogramme{};

    for (int l = 1; l < gris.rows - 1; ++l)
        for (int c = 1; c < gris.cols - 1; ++c)
        {
            const uchar centre = gris.at<uchar>(l, c);
            int code = 0;
            for (int k = 0; k < 8; ++k)
                code = (code << 1) | (gris.at<uchar>(l + dl[k], c + dc[k]) > centre ? 1 : 0);
            ++histogramme[code];
        }
    return histogramme;
}

// Images rangees dans un sous-dossier "free" ou "busy", dans un ordre melange.
std::vector<std::string> listerImages(const std::string& racine, const std::string& classe)
{
    std::vector<cv::String> tous;
    cv::glob(racine + "/*.jpg", tous, true);  // true : cherche aussi dans les sous-dossiers

    std::vector<std::string> images;
    for (const auto& f : tous)
    {
        std::string chemin = f;
        std::replace(chemin.begin(), chemin.end(), '\\', '/');
        if (chemin.find("/" + classe + "/") != std::string::npos)
            images.push_back(chemin);
    }

    // Melange avec une graine fixe : memes images a chaque execution.
    std::sort(images.begin(), images.end());
    std::mt19937 generateur(42);
    std::shuffle(images.begin(), images.end(), generateur);
    return images;
}

// Ajoute N exemples a partir de la position "debut".
bool ajouter(std::vector<Exemple>& jeu, const std::vector<std::string>& images, int debut, int label)
{
    for (int i = debut; i < debut + N; ++i)
    {
        const cv::Mat gris = cv::imread(images[i], cv::IMREAD_GRAYSCALE);
        if (gris.empty())
        {
            std::cerr << "Image illisible : " << images[i] << '\n';
            return false;
        }
        jeu.push_back({ calculerLBP(gris), label });
    }
    return true;
}

// Une ligne par image : 256 valeurs puis le label, separes par des espaces.
void ecrire(const std::string& nom, const std::vector<Exemple>& jeu)
{
    std::ofstream fichier(nom);
    for (const auto& e : jeu)
    {
        for (int v : e.lbp) fichier << v << ' ';
        fichier << e.label << '\n';
    }
}

// SAD : somme des valeurs absolues des differences.
long distanceSAD(const std::array<int, 256>& a, const std::array<int, 256>& b)
{
    long somme = 0;
    for (int i = 0; i < 256; ++i) somme += std::abs(a[i] - b[i]);
    return somme;
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/CNRPark";

    const std::vector<std::string> libres = listerImages(racine, "free");
    const std::vector<std::string> occupees = listerImages(racine, "busy");
    std::cout << libres.size() << " images libres, " << occupees.size() << " occupees\n";
    if (libres.size() < 2 * N || occupees.size() < 2 * N)
    {
        std::cerr << "Il faut au moins " << 2 * N << " images par classe dans " << racine << '\n';
        return 1;
    }

    // Les 100 premieres images servent au training, les 100 suivantes au test.
    std::vector<Exemple> training, test;
    if (!ajouter(training, libres, 0, 0) || !ajouter(training, occupees, 0, 1) ||
        !ajouter(test, libres, N, 0) || !ajouter(test, occupees, N, 1))
        return 1;

    ecrire("training.txt", training);
    ecrire("test.txt", test);

    // confusion[reel][predit]
    int confusion[2][2] = { { 0, 0 }, { 0, 0 } };
    for (const auto& t : test)
    {
        long meilleur = -1;
        int predit = 0;
        for (const auto& e : training)
        {
            const long d = distanceSAD(t.lbp, e.lbp);
            if (meilleur < 0 || d < meilleur)
            {
                meilleur = d;
                predit = e.label;
            }
        }
        ++confusion[t.label][predit];
    }

    const int vp = confusion[1][1], fp = confusion[0][1];
    const int fn = confusion[1][0], vn = confusion[0][0];

    std::cout << "\nMatrice de confusion   predit libre   predit occupe\n"
              << "reel libre             " << vn << "             " << fp << '\n'
              << "reel occupe            " << fn << "             " << vp << '\n';
    std::cout << "\nReconnaissance : " << 100.0 * (vp + vn) / test.size() << " %\n";
    if (vp + fp > 0) std::cout << "Precision      : " << 100.0 * vp / (vp + fp) << " %\n";
    if (vp + fn > 0) std::cout << "Rappel         : " << 100.0 * vp / (vp + fn) << " %\n";
    return 0;
}
