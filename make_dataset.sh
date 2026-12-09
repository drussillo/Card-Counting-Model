#!/usr/bin/env bash
# 
#
# go to https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification,
# download archive.zip and place in final/
# then run this script from final/ (requires 7zip)

shopt -s nullglob

format_data() {
    rm -rf "joker/"
    ranks=("ace" "two" "three" "four" "five" "six" "seven" "eight" "nine" "ten" "jack" "queen" "king")
    targets=("a" "2" "3" "4" "5" "6" "7" "8" "9" "10" "j" "q" "k")

    samplecount=1

    for i in "${!ranks[@]}"; do
        samplecount=1
        r=${ranks[i]}
        t=${targets[i]}

        mkdir "$t"
        for directory in *"${ranks[i]}"*; do  
            for file in $(ls "$directory"); do
                # echo "mv $directory/$file $t/$samplecount.jpg"
                mv -v "$directory"/"$file" "$t"/"$samplecount.jpg"
                ((samplecount++))
            done
            rm -r "$directory"
        done
    done
}



if [[ ! -e data/ ]]; then
    mkdir data/
    cp -v archive.zip data/
    cd data/
    7z x archive.zip
    cd "../"
fi

cd data/

data_splits=("train" "test" "valid")
for split in ${data_splits[@]}; do
    cd $split
    format_data
    cd "../"
done



